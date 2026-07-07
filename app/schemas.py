from pydantic import BaseModel, Field


class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source: str = Field(default="unnamed-document")


class IngestResponse(BaseModel):
    doc_id: str
    source: str
    chunk_count: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = None
    use_cache: bool = True


class SourceHit(BaseModel):
    source: str
    chunk_index: int
    score: float


class ValidationResult(BaseModel):
    is_uncertain: bool
    is_grounded: bool
    vocabulary_overlap: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceHit]
    validation: ValidationResult
    cache_hit: bool


class DeleteResponse(BaseModel):
    doc_id: str
    deleted: bool
