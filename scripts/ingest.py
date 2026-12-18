import json
from pathlib import Path
from src.embedder import PaperEmbedder
from src.endee_store import EndeePaperStore


def main():
    papers = json.loads(Path("data/papers.json").read_text(encoding="utf-8"))

    embedder = PaperEmbedder()
    store = EndeePaperStore(dimension=embedder.dim)
    store.create_collection_if_needed()

    vectors = [embedder.embed_paper(p) for p in papers]
    store.upsert_papers(papers, vectors)
    print(f"Indexed {len(papers)} papers into Endee collection '{store.collection_name}'.")


if __name__ == "__main__":
    main()