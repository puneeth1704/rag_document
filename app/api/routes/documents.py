from fastapi import APIRouter, HTTPException, UploadFile, File

from app.rag.pipeline import pipeline
from app.schemas import IngestResponse, IngestTextRequest, DeleteResponse

router = APIRouter()


@router.post("/text", response_model=IngestResponse, status_code=201)
async def ingest_text(payload: IngestTextRequest):
    try:
        result = pipeline.ingest(payload.text, source=payload.source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return result


@router.post("/file", response_model=IngestResponse, status_code=201)
async def ingest_file(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="Only UTF-8 text files are supported in this template",
        )
    try:
        result = pipeline.ingest(text, source=file.filename or "uploaded-file")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return result


@router.get("/")
async def list_documents():
    return pipeline.documents


@router.delete("/{doc_id}", response_model=DeleteResponse)
async def delete_document(doc_id: str):
    deleted = pipeline.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return DeleteResponse(doc_id=doc_id, deleted=True)
