from pydantic import BaseModel, Field
from typing import List, Optional


class PaperRecord(BaseModel):
    id: str
    title: str
    authors: str
    year: int
    topic: str
    venue: str
    abstract: str


class SearchRequest(BaseModel):
    query: str = Field(..., example="how to search similar text embeddings fast")
    top_k: int = Field(default=3, ge=1, le=10)
    topic: Optional[str] = Field(default=None, example="Vector Search")
    min_year: Optional[int] = Field(default=None, example=2019)


class CitationResponse(BaseModel):
    paper_id: str
    title: str
    apa: str
    bibtex: str