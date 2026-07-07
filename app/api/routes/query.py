from fastapi import APIRouter

from app.rag.pipeline import pipeline
from app.schemas import QueryRequest, QueryResponse

router = APIRouter()


@router.post("/", response_model=QueryResponse)
async def query_documents(payload: QueryRequest):
    result = pipeline.query(
        question=payload.question, top_k=payload.top_k, use_cache=payload.use_cache
    )
    return result
