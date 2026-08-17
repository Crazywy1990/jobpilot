"""Retrieval layer (Module 3): semantic search over the user's resume.

What gets indexed: the master resume, chunked into natural units (bullets and
section fragments). What queries it: requirement-like chunks extracted from a
job description. Retrieval returns the resume evidence most semantically
related to each requirement - the grounding for fit scoring now, and for
resume tailoring in Module 4.

Storage/embeddings are pluggable:
  - ChromaDB persistent store with its default local sentence-transformer
    embedder (preferred; used on the user's machine).
  - LexicalStore + TF-IDF fallback: dependency-free, used for offline
    tests and CI. Lexical rather than truly semantic, same interface.

A similarity threshold (retrieval.min_sim in config) guards the main failure
mode: top-k always returns *something*, even when nothing is actually
relevant. Below-threshold matches are reported as 'no supporting evidence'
instead of being passed off as grounding.
"""
import hashlib
import json
import math
import re
from pathlib import Path

# ------------------------------------------------------------------ chunking

def chunk_resume(text: str) -> list[dict]:
    """Split a markdown resume into bullet/section chunks."""
    chunks, section = [], ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            section = line.lstrip("# ").strip()
            continue
        if line.startswith(("-", "*")):
            body = line.lstrip("-* ").strip()
            if len(body.split()) >= 4:
                chunks.append({"text": body, "section": section})
        elif len(line.split()) >= 6:
            chunks.append({"text": line, "section": section})
    return [dict(c, id=f"r{i}") for i, c in enumerate(chunks)]


def chunk_jd(text: str, max_words: int = 28, max_chunks: int = 10) -> list[str]:
    """Split a job description into requirement-sized pieces."""
    text = re.sub(r"<[^>]+>", " ", text)
    parts = re.split(r"(?<=[.!?;])\s+|\n+|•", text)
    out, buf = [], ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len((buf + " " + p).split()) <= max_words:
            buf = (buf + " " + p).strip()
        else:
            if len(buf.split()) >= 5:
                out.append(buf)
            buf = p
    if len(buf.split()) >= 5:
        out.append(buf)
    return out[:max_chunks]


# ---------------------------------------------------------------- embedders

class TfidfEmbedder:
    """Dependency-free TF-IDF vectors over the indexed corpus.

    Fallback only - it is lexical, not semantic. Used when a local
    sentence-transformer model is unavailable (offline CI, blocked download).
    Rare, meaningful terms (Collibra, dbt, Looker) dominate, so an unmatched
    requirement scores near zero instead of picking up noise, which is what
    the min_sim threshold needs to work.
    """
    name = "tfidf"

    def __init__(self, idf: dict | None = None):
        self.idf = idf or {}

    @staticmethod
    def _toks(t: str) -> list[str]:
        return re.findall(r"[a-z][a-z+#.]{1,}", t.lower())

    def fit(self, corpus: list[str]) -> None:
        n = len(corpus) or 1
        df: dict[str, int] = {}
        for doc in corpus:
            for tok in set(self._toks(doc)):
                df[tok] = df.get(tok, 0) + 1
        self.idf = {t: math.log((n + 1) / (c + 0.5)) + 1.0 for t, c in df.items()}

    def __call__(self, texts: list[str]) -> list[dict]:
        out = []
        for t in texts:
            toks = self._toks(t)
            tf: dict[str, float] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0.0) + 1.0
            # unseen query terms get a high idf: they are rare by definition
            default_idf = (max(self.idf.values()) if self.idf else 1.0)
            vec = {tok: f * self.idf.get(tok, default_idf) for tok, f in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            out.append({k: v / norm for k, v in vec.items()})
        return out

    @staticmethod
    def cosine(a: dict, b: dict) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(k, 0.0) for k, v in a.items())


# ------------------------------------------------------------------- stores

class LexicalStore:
    """Sparse TF-IDF store persisted as JSON. Dependency-free fallback."""

    def __init__(self, path: str):
        self.path = Path(path) / "lexical_index.json"
        self.docs, self.vecs = [], []
        self.embedder = TfidfEmbedder()
        if self.path.exists():
            d = json.loads(self.path.read_text())
            self.docs, self.vecs = d["docs"], d["vecs"]
            self.embedder = TfidfEmbedder(d["idf"])

    def rebuild(self, chunks: list[dict]):
        self.docs = chunks
        texts = [c["text"] for c in chunks]
        self.embedder = TfidfEmbedder()
        self.embedder.fit(texts)
        self.vecs = self.embedder(texts)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"docs": self.docs, "vecs": self.vecs,
                                         "idf": self.embedder.idf}))

    def query(self, text: str, k: int = 4) -> list[dict]:
        if not self.docs:
            return []
        q = self.embedder([text])[0]
        sims = [TfidfEmbedder.cosine(q, v) for v in self.vecs]
        order = sorted(range(len(sims)), key=lambda i: -sims[i])[:k]
        return [dict(self.docs[i], sim=round(sims[i], 3)) for i in order]


class ChromaStore:
    """ChromaDB persistent store with its default local embedder."""
    def __init__(self, path: str):
        import chromadb                       # raises ImportError if absent
        self.client = chromadb.PersistentClient(path=path)
        self.col = self.client.get_or_create_collection("resume")

    def rebuild(self, chunks: list[dict]):
        try:
            self.client.delete_collection("resume")
        except Exception:
            pass
        self.col = self.client.get_or_create_collection("resume")
        self.col.add(ids=[c["id"] for c in chunks],
                     documents=[c["text"] for c in chunks],
                     metadatas=[{"section": c["section"]} for c in chunks])

    def query(self, text: str, k: int = 4) -> list[dict]:
        r = self.col.query(query_texts=[text], n_results=k)
        out = []
        for i, doc in enumerate(r["documents"][0]):
            out.append({"id": r["ids"][0][i], "text": doc,
                        "section": (r["metadatas"][0][i] or {}).get("section", ""),
                        "sim": round(1 - r["distances"][0][i], 3)})
        return out


MARKER = "backend.txt"


def _marker_path(index_path: str) -> Path:
    return Path(index_path) / MARKER


def _record_backend(index_path: str, backend: str) -> None:
    p = _marker_path(index_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(backend)


def open_store(index_path: str, prefer: str = "chroma"):
    """Open the store that actually built this index.

    Falls back on ANY failure - missing package, unavailable embedder model,
    blocked model download - not just ImportError. Retrieval degrading must
    never take down the whole run, the same principle as the search ladder.
    A marker file records which backend built the index so queries always use
    the matching one.
    """
    marker = _marker_path(index_path)
    if marker.exists():
        prefer = "chroma" if marker.read_text().strip() == "chromadb" else "lexical"
    if prefer == "chroma":
        try:
            return ChromaStore(index_path), "chromadb"
        except Exception:
            pass
    return LexicalStore(index_path), "lexical-fallback"


# ------------------------------------------------------------ retrieval API

def build_index(resume_text: str, index_path: str, prefer: str = "chroma"):
    """Build the index, falling back to the dependency-free store if the
    preferred backend cannot embed (e.g. no local model available)."""
    chunks = chunk_resume(resume_text)
    _marker_path(index_path).unlink(missing_ok=True)
    if prefer == "chroma":
        try:
            store = ChromaStore(index_path)
            store.rebuild(chunks)                 # embeds here - real test
            _record_backend(index_path, "chromadb")
            return len(chunks), "chromadb"
        except Exception as e:
            print(f"  [rag] chroma unavailable ({type(e).__name__}) - "
                  "using numpy fallback store")
    store = LexicalStore(index_path)
    store.rebuild(chunks)
    _record_backend(index_path, "lexical-fallback")
    return len(chunks), "lexical-fallback"


def evidence_for_jd(jd_text: str, index_path: str, k: int = 4,
                    min_sim: float = 0.25, prefer: str = "chroma") -> list[dict]:
    """For each JD requirement chunk, retrieve supporting resume evidence.

    Returns one record per JD chunk: the requirement, its best-matching resume
    chunks above threshold, and the best similarity (0 if nothing qualifies).
    """
    store, _ = open_store(index_path, prefer)
    results = []
    for req in chunk_jd(jd_text):
        hits = [h for h in store.query(req, k=k) if h["sim"] >= min_sim]
        results.append({
            "requirement": req,
            "evidence": hits,
            "best_sim": max((h["sim"] for h in hits), default=0.0),
        })
    return results


# ------------------------------------------------- near-duplicate collapsing

def _posting_text(p) -> str:
    """Text used to judge whether two postings are the same job."""
    return f"{p.title} {p.company} {p.description[:1200]}"


def collapse_near_duplicates(postings: list, thresholds: dict | None = None,
                             index_path: str | None = None,
                             prefer: str = "chroma") -> tuple[list, list[dict]]:
    """Merge postings that are semantically the same job.

    Exact title+company dedupe misses the common real case: the same role
    listed by 'PNC' and 'PNC Bank', or one agency reposting a client's job.
    Those are not two opportunities, and showing them twice wastes the user's
    review time and inflates the shortlist.

    Greedy single-pass clustering over embeddings of title+company+description:
    each posting either joins the first cluster it is similar enough to, or
    starts its own. The kept representative is the posting with the longest
    description (usually the fuller original); the others are attached as
    alternates so no source is lost.

    Returns (kept_postings, merge_log).
    """
    if len(postings) < 2:
        return postings, []

    thresholds = thresholds or {"semantic": 0.90, "lexical": 0.65}
    texts = [_posting_text(p) for p in postings]
    vecs, sim, backend = _embed_for_dedupe(texts, index_path, prefer)
    # Thresholds are backend-specific on purpose: sentence embeddings put
    # paraphrases of the same job around 0.95, while TF-IDF puts the same pair
    # near 0.70 because it only sees shared words. One number cannot serve both.
    threshold = thresholds["semantic"] if backend == "semantic" else thresholds["lexical"]

    order = sorted(range(len(postings)), key=lambda i: -len(postings[i].description))
    clusters: list[list[int]] = []
    for i in order:
        placed = False
        for cl in clusters:
            if sim(vecs[i], vecs[cl[0]]) >= threshold:
                cl.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])

    kept, log = [], []
    for cl in clusters:
        rep = postings[cl[0]]
        kept.append(rep)
        if len(cl) > 1:
            alts = [postings[j] for j in cl[1:]]
            rep.duplicates = [{"title": a.title, "company": a.company,
                               "url": a.url, "source": a.source} for a in alts]
            log.append({
                "kept": f"{rep.title} - {rep.company}",
                "merged": [f"{a.title} - {a.company}" for a in alts],
                "similarity": round(max(sim(vecs[cl[0]], vecs[j]) for j in cl[1:]), 3),
                "backend": backend,
            })
    kept.sort(key=lambda p: postings.index(p))
    return kept, log


def _embed_for_dedupe(texts: list[str], index_path: str | None, prefer: str):
    """Embed posting texts with the same backend retrieval uses.

    Returns (vectors, similarity_fn, backend_name). Falls back to TF-IDF
    fitted on the postings themselves when no sentence-transformer backend is
    available.
    """
    if prefer == "chroma" and index_path:
        try:
            import chromadb
            from chromadb.utils import embedding_functions
            ef = embedding_functions.DefaultEmbeddingFunction()
            vecs = ef(texts)
            def cos(a, b):
                num = sum(x * y for x, y in zip(a, b))
                na = math.sqrt(sum(x * x for x in a)) or 1.0
                nb = math.sqrt(sum(x * x for x in b)) or 1.0
                return num / (na * nb)
            return vecs, cos, "semantic"
        except Exception:
            pass
    emb = TfidfEmbedder()
    emb.fit(texts)
    return emb(texts), TfidfEmbedder.cosine, "lexical"
