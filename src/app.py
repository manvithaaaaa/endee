import time
from fastapi import FastAPI
from src.schemas import SearchRequest
from src.embedder import PaperEmbedder
from src.endee_store import EndeePaperStore

app = FastAPI(title="Hybrid Research Paper & Citation Finder (Endee)")

embedder = PaperEmbedder()
store = EndeePaperStore(dimension=embedder.dim)


def format_apa(p: dict) -> str:
    return f"{p['authors']} ({p['year']}). {p['title']}. {p['venue']}."


def format_bibtex(p: dict) -> str:
    return (
        f"@inproceedings{{{p['id']},\n"
        f"  title={{{p['title']}}},\n"
        f"  author={{{p['authors']}}},\n"
        f"  booktitle={{{p['venue']}}},\n"
        f"  year={{{p['year']}}}\n"
        f"}}"
    )


@app.get("/health")
def health():
    return {"status": "ok", "collection": store.collection_name}


@app.post("/search")
def search_papers(req: SearchRequest):
    t0 = time.perf_counter()
    q_vec = embedder.embed_text(req.query)
    hits = store.search(
        query_vector=q_vec,
        top_k=req.top_k,
        topic=req.topic,
        min_year=req.min_year,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    for h in hits:
        p = h["paper"]
        if p:
            h["citations"] = {
                "apa": format_apa(p),
                "bibtex": format_bibtex(p),
            }

    return {
        "query": req.query,
        "latency_ms": latency_ms,
        "count": len(hits),
        "results": hits,
    }