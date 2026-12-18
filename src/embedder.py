from typing import List
from sentence_transformers import SentenceTransformer


class PaperEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_text(self, text: str) -> List[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()

    def embed_paper(self, paper: dict) -> List[float]:
        rich_text = (
            f"{paper['title']} | Topic: {paper['topic']} | "
            f"Venue: {paper['venue']} | {paper['abstract']}"
        )
        return self.embed_text(rich_text)