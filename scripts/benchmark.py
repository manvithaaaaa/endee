import time
from src.embedder import PaperEmbedder
from src.endee_store import EndeePaperStore

TEST_CASES = [
    ("how to explain black-box ML predictions", "paper_002"),
    ("combining LLMs with vector database retrieval", "paper_003"),
    ("fast nearest neighbor graph search", "paper_005"),
    ("siamese network sentence embeddings", "paper_008"),
    ("self-attention transformer without recurrence", "paper_001"),
]


def main():
    embedder = PaperEmbedder()
    store = EndeePaperStore(dimension=embedder.dim)

    top1_hits = 0
    top3_hits = 0
    latencies = []

    for query, expected_id in TEST_CASES:
        t0 = time.perf_counter()
        vec = embedder.embed_text(query)
        results = store.search(vec, top_k=3)
        latencies.append((time.perf_counter() - t0) * 1000)

        ids = [r["paper"].get("id") for r in results]
        if ids and ids[0] == expected_id:
            top1_hits += 1
        if expected_id in ids:
            top3_hits += 1
        print(f"Query: {query!r} -> Top-3 IDs: {ids} (expected: {expected_id})")

    n = len(TEST_CASES)
    print(f"\nTop-1 Accuracy: {top1_hits}/{n} ({top1_hits / n * 100:.1f}%)")
    print(f"Top-3 Recall:   {top3_hits}/{n} ({top3_hits / n * 100:.1f}%)")
    print(f"Avg Latency:    {sum(latencies) / n:.2f} ms")


if __name__ == "__main__":
    main()