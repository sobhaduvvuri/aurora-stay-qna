
from langchain_openai import ChatOpenAI
import math, os, re
from collections import Counter

# ---- Hybrid retrieval (identical to the notebook version that was evaluated) ----

import math, re
from collections import Counter

# ---------- lightweight BM25 (no extra dependency, so the same code runs in the Flask container) ----------
_STOP = set("the a an and or of to in on at for is are was be by with as it its that this from if not can do does did i my me we you your what when how who which will would should could there any aurorastay".split())

def _tokens(text):
    return [w for w in re.findall(r"\$?\d[\d,.:]*|[a-z][a-z\-]+", text.lower()) if w not in _STOP]

class BM25Index:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(_tokens(d.page_content)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def rank_scored(self, query, top=20):
        q = _tokens(query)
        scores = []
        for i, t in enumerate(self.tf):
            s = 0.0
            for w in q:
                if w in t:
                    s += self.idf[w] * t[w] * (self.k1 + 1) / (t[w] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [(self.docs[i], scores[i]) for i in order[:top] if scores[i] > 0]

    def rank(self, query, top=20):
        return [doc for doc, _ in self.rank_scored(query, top)]

# ---------- property detection: "ASH-CHI", "Chicago", "Loop" -> ASH-CHI ----------
def property_aliases(docs):
    """Names each property can be called by, merged from every row that mentions it."""
    aliases = {}
    for d in docs:
        code = d.metadata.get("property")
        if not code:
            continue
        first = d.page_content.split("Property: ", 1)[1].split(";")[0]      # e.g. "ASH-CHI Loop, Chicago IL"
        words = re.findall(r"[A-Za-z]+", first.replace(code, ""))
        names = {w.lower() for w in words if len(w) > 2 and w.upper() != w}   # neighbourhood + city, not the state code
        aliases.setdefault(code, {code.lower()}).update(names)
    return aliases

def detect_properties(query, aliases):
    q = set(re.findall(r"[a-z][a-z\-]+", query.lower()))
    return {code for code, names in aliases.items() if names & q}

_INDEX_CACHE = {}
PROPERTY_BOOST = 2.0     # weight of the property-only ranking in the fusion
DOMINANCE = 2.0          # a keyword hit scoring this many times the runner-up keeps a guaranteed slot
EXPANSION_WEIGHT = 1.0   # the rewritten question votes as strongly as the original: a rule that only the policy wording finds must be able to outrank weak matches
# Words that show a question is about the policy document itself (code, dates, owner) rather than its content
DOCUMENT_TERMS = {"effective", "review", "owner", "version", "as-01", "as-02", "as-03", "as-04"}

def get_search_index(vectorstore):
    """Build the keyword index and property aliases once per vector store."""
    key = id(vectorstore)
    if key not in _INDEX_CACHE:
        docs = list(vectorstore.docstore._dict.values())
        _INDEX_CACHE[key] = (BM25Index(docs), property_aliases(docs))
    return _INDEX_CACHE[key]

# Retrieve the top-k relevant chunks: dense + keyword search, fused, then property-filtered
def retrieve_docs(query: str, k: int = 4, vectorstore=None, fetch_k: int = 30, extra_query: str = None) -> list:
    index, aliases = get_search_index(vectorstore)

    # Cover-page chunks (policy code, effective date, owner) match any question that mentions "AuroraStay",
    # so they are returned only when the question is about the policy document itself
    wants_cover = bool(DOCUMENT_TERMS & set(re.findall(r"[a-z0-9\-]+", query.lower())))
    keep = lambda d: wants_cover or d.metadata.get("content_type") != "cover"

    dense = [d for d in vectorstore.similarity_search(query, k=fetch_k) if keep(d)]
    scored = [(d, s) for d, s in index.rank_scored(query, top=fetch_k) if keep(d)]
    rankings = [(dense, 1.0), ([d for d, _ in scored], 1.0)]

    # A rewritten version of the question (guest wording -> policy wording) adds two more rankings
    if extra_query:
        rankings.append(([d for d in vectorstore.similarity_search(extra_query, k=fetch_k) if keep(d)], EXPANSION_WEIGHT))
        rankings.append(([d for d, _ in index.rank_scored(extra_query, top=fetch_k) if keep(d)], EXPANSION_WEIGHT))

    # If the question names a property (code, city or neighbourhood), add a third ranking made of that
    # property's rows only, so they are not crowded out by generic chunks or by other properties' rows
    mentioned = detect_properties(query, aliases)
    if mentioned:
        own_rows = [d for d in index.rank(query, top=len(index.docs)) if d.metadata.get("property") in mentioned]
        rankings.append((own_rows, PROPERTY_BOOST))

    # Reciprocal rank fusion: a chunk ranked highly by any retriever rises to the top
    fused, by_key = {}, {}
    for ranking, weight in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc.page_content] = fused.get(doc.page_content, 0.0) + weight / (60 + rank)
            by_key[doc.page_content] = doc
    ranked = sorted(by_key.values(), key=lambda d: fused[d.page_content], reverse=True)

    # Drop the property rows that belong to other properties than the ones the question names
    if mentioned:
        ranked = [d for d in ranked if d.metadata.get("property") in (None, *mentioned)]
    results = ranked[:k]

    # Fusion ignores score size, so a chunk that is an overwhelming exact-term match (for example the
    # "Double Queen" row) could be outvoted by several chunks that both searches rate only moderately.
    # Such a dominant keyword hit therefore keeps a guaranteed slot.
    if len(scored) > 1 and scored[0][1] >= DOMINANCE * scored[1][1]:
        top_hit = scored[0][0]
        allowed = not mentioned or top_hit.metadata.get("property") in (None, *mentioned)
        if allowed and all(d.page_content != top_hit.page_content for d in results):
            results = [top_hit] + results[: k - 1]
    return results

def retrieve(query: str, k: int = 4, vectorstore=None, extra_query: str = None) -> list[str]:
    # Return each chunk with its content and the metadata used for citing the source
    # (the local file path is dropped: it means nothing to the LLM or to hotel staff)
    chunks = []
    for r in retrieve_docs(query, k=k, vectorstore=vectorstore, extra_query=extra_query):
        meta = {key: r.metadata[key] for key in ("document", "section", "also_in") if key in r.metadata}
        chunks.append(f"Content:\n{r.page_content}\n\nMetadata:\n{meta}")
    return chunks

# Define the generation function that prompts the LLM with retrieved context
# (kept identical to the `generate` function tested in the notebook)
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    1. Use only information explicitly stated in the retrieved policy information. Do not use outside knowledge, assumptions, or typical hotel practice.
    2. Policies differ by property. If the question names a property, use only that property's values (fees, check-in and check-out times, parking, pets, breakfast). Never substitute a value from another property or a group-wide baseline when a property-specific value is available.
    3. If the question names a property, room type, or rate plan that does not appear in the retrieved information, say it is not covered and suggest checking the live property profile or contacting the property team. Do not guess.
    4. Answer every part of the question (for example two properties, or a fee and a refund). Give exact amounts, times, deadlines, and limits as written.
    5. Include the conditions, exceptions, approvals, and escalation steps that change the answer (for example manager approval, the reservation confirmation controlling, service animals not being charged a pet fee). Do not promise refunds, fee waivers, or exceptions the policy does not guarantee.
    6. Do not include unrelated information from the retrieved policy information. Keep the answer concise, clear, and in plain language for hotel staff.
    7. Do not invent fees, limits, deadlines, or procedures that are not in the retrieved information.
    8. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        and, when helpful, state what is missing or who to contact. If the retrieved information conflicts, clearly mention the conflict.
    9. End with one line starting "Sources:" that lists the document names and sections you used, taken from the chunk headers in square brackets.
    """

    # Show each chunk separately so the LLM reads real line breaks instead of an escaped Python list
    context = "\n\n".join(
        f"[Chunk {i}]\n{chunk}" for i, chunk in enumerate(retrieved_chunks, start=1)
    )

    prompt = f"""
    You are an AI assistant that helps AuroraStay Hotels staff answer guest questions using the hotel group's internal policy documents.

    User Query:
    {query}

    Retrieved Policy Information:
    {context}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

USE_QUERY_REWRITE = True   # set to False to retrieve with the guest's original wording only

def rewrite_query(query: str, model):
    """Restate a guest's wording in the vocabulary of the policy documents (e.g. 'loud' -> 'noise, quiet hours')."""
    prompt = f"""Rewrite the hotel guest question below as a short search query that uses the wording of hotel policy documents (for example: quiet hours, noise, cancellation deadline, no-show, pet fee, incidentals authorization hold, service animal, late checkout). Keep property names, property codes and rate plans exactly as written. Return only the search query.

Question: {query}
Search query:"""
    try:
        rewritten = model.invoke(prompt).content.strip().strip('"')
    except Exception:
        return None            # if the rewrite call fails, retrieval simply uses the original question
    return rewritten[:300] or None

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 4,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks (using the original question plus a policy-wording rewrite of it)
    search_query = rewrite_query(query, model) if USE_QUERY_REWRITE else None
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore, extra_query=search_query)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
