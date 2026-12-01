
from pathlib import Path
import sys
import shutil
import uuid
from .hybrid_search import hybrid_search
from .reranker import rerank_chunks

from fastapi import FastAPI, File, HTTPException, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# Make backend/app modules importable when running
# the application through Uvicorn from the project root.
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parents[1]

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


from .parser import extract_pdf_pages
from .chunker import create_semantic_chunks, generate_embeddings
from .vector_store import index_chunks_to_db, query_vector_db
from .llm import generate_rag_response
from .tasks import celery_app, process_pdf_async
from celery.result import AsyncResult
from .cache import get_cached_response, set_cached_response
from .rate_limiter import check_rate_limit


app = FastAPI(
    title="DocuMind - Enterprise Document Intelligence API",
    description=(
        "API for PDF processing, vector indexing, "
        "and document-based question answering."
    ),
    version="1.0.0",
)


# Allow the local React frontend to connect later.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/")
def root():
    return {
        "status": "online",
        "message": "DocuMind API is running!",
    }


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload, process, embed, and index a PDF."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    upload_dir = PROJECT_ROOT / "data" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Use a generated filename instead of trusting the
    # filename supplied by the user.
    safe_filename = f"{uuid.uuid4().hex}.pdf"
    temp_file_path = upload_dir / safe_filename

    try:
        with temp_file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # PDF processing pipeline
        pages = extract_pdf_pages(str(temp_file_path))

        if not pages:
            raise HTTPException(
                status_code=400,
                detail="No readable pages found in the PDF.",
            )

        chunks = create_semantic_chunks(pages)
        embedded_chunks = generate_embeddings(chunks)

        index_chunks_to_db(embedded_chunks)

        return {
            "filename": file.filename,
            "status": "success",
            "total_pages": len(pages),
            "total_chunks": len(chunks),
            "message": "PDF processed and indexed successfully.",
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process PDF: {str(e)}",
        )

    finally:
        # Remove the temporary uploaded PDF after processing.
        if temp_file_path.exists():
            temp_file_path.unlink()

        await file.close()


@app.post("/api/upload-async", status_code=202)
async def upload_document_async(file: UploadFile = File(...)):
    """Save a PDF and send it to Celery for background processing."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    upload_dir = PROJECT_ROOT / "data" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    document_id = uuid.uuid4().hex
    temp_file_path = upload_dir / f"{document_id}.pdf"

    try:
        with temp_file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Submit the PDF-processing job to Celery.
        task = process_pdf_async.delay(
            str(temp_file_path),
            document_id,
        )

        return {
            "filename": file.filename,
            "document_id": document_id,
            "task_id": task.id,
            "status": "queued",
            "message": "PDF uploaded. Background processing has been queued.",
        }

    except Exception as e:
        if temp_file_path.exists():
            temp_file_path.unlink()

        raise HTTPException(
            status_code=500,
            detail=f"Failed to queue PDF processing: {str(e)}",
        )

    finally:
        await file.close()


@app.get("/api/task-status/{task_id}")
def get_task_status(task_id: str):
    """Check the progress or result of a Celery task."""

    task = AsyncResult(task_id, app=celery_app)

    response = {
        "task_id": task_id,
        "state": task.state,
    }

    if task.state == "PROCESSING":
        response["message"] = task.info.get(
            "status",
            "Processing PDF...",
        )

    elif task.state == "SUCCESS":
        response["message"] = "PDF processed successfully."
        response["result"] = task.result

    elif task.state == "FAILURE":
        response["message"] = "PDF processing failed."
        response["error"] = str(task.result)

    elif task.state == "PENDING":
        response["message"] = "Task is waiting in the queue."

    elif task.state == "STARTED":
        response["message"] = "Task has started."

    return response




@app.post("/api/query")
def query_document(request_data: QueryRequest, request: Request):
    """Query documents with Redis caching and rate limiting."""

    # 1. Enforce rate limit: 10 queries per IP per 60 seconds.
    check_rate_limit(
        request,
        max_requests=10,
        window_seconds=60,
    )

    query_str = request_data.query.strip()

    if not query_str:
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty.",
        )

    try:
        # 2. Check Redis cache first.
        cached_result = get_cached_response(
            query_str,
            request_data.top_k,
        )

        if cached_result is not None:
            cached_result["cached"] = True
            return cached_result

        # 3. Cache miss: run hybrid retrieval.
        # Step 1: Retrieve a larger candidate pool using hybrid search
        candidate_chunks = hybrid_search(query_str, top_n=12)

        # Step 2: Rerank candidates using the cross-encoder
        retrieved_chunks = rerank_chunks(
            query_str,
            candidate_chunks,
            top_k=request_data.top_k,
        )

        # 4. Generate the RAG response.
        response_data = generate_rag_response(
            query_str,
            retrieved_chunks,
        )

        full_response = {
            "query": query_str,
            **response_data,
            "cached": False,
        }

        # 5. Store the response for future identical queries.
        set_cached_response(
            query_str,
            request_data.top_k,
            full_response,
        )

        return full_response

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Query execution failed: {str(e)}",
        )
