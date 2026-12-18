import os
from typing import Dict, List, Optional
from dotenv import load_dotenv
from endee import Endee

load_dotenv()


class EndeePaperStore:
    def __init__(self, collection_name: str = "research_papers", dimension: int = 384):
        self.collection_name = collection_name
        self.dimension = dimension

        token = os.getenv("ENDEE_AUTH_TOKEN")
        if not token:
            raise ValueError("ENDEE_AUTH_TOKEN is missing. Add it to your .env file.")

        self.client = Endee(token)
        self.collection = None

    def create_collection_if_needed(self) -> None:
        try:
            self.collection = self.client.get_collection(self.collection_name)
        except Exception:
            self.client.create_collection(
                name=self.collection_name,
                fields=[
                    {
                        "name": "embedding",
                        "type": "vector",
                        "params": {
                            "dimension": self.dimension,
                            "space_type": "cosine",
                            "precision": "int8",
                        },
                    }
                ],
            )
            self.collection = self.client.get_collection(self.collection_name)

    def _get_collection(self):
        if self.collection is None:
            self.collection = self.client.get_collection(self.collection_name)
        return self.collection

    def upsert_papers(self, papers: List[Dict], vectors: List[List[float]]) -> None:
        col = self._get_collection()
        objects = []
        for paper, vec in zip(papers, vectors):
            objects.append(
                {
                    "id": paper["id"],
                    "meta": paper,
                    "filter": {
                        "topic": paper["topic"],
                        "year": paper["year"],
                        "venue": paper["venue"],
                    },
                    "fields": {"embedding": vec},
                }
            )
        col.upsert(objects)

    def search(
        self,
        query_vector: List[float],
        top_k: int = 3,
        topic: Optional[str] = None,
        min_year: Optional[int] = None,
    ) -> List[Dict]:
        col = self._get_collection()

        filters = []
        if topic:
            filters.append({"topic": {"$eq": topic}})
        if min_year is not None:
            filters.append({"year": {"$gte": min_year}})

        kwargs = {
            "fields": {
                "embedding": {
                    "query": query_vector,
                    "limit": top_k,
                }
            }
        }
        if filters:
            kwargs["filter"] = filters

        res = col.search(**kwargs)
        hits = []
        for hit in res.get("results", {}).get("embedding", []):
            hits.append(
                {
                    "paper": hit.get("meta", {}),
                    "similarity": round(float(hit.get("similarity", 0.0)), 4),
                }
            )
        return hits