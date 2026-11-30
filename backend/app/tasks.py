
from pathlib import Path

from celery import Celery

from .parser import extract_pdf_pages
from .chunker import create_semantic_chunks, generate_embeddings
from .vector_store import index_chunks_to_db


# Redis is our Celery message broker and result backend.
celery_app = Celery(
    "documind",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/1",
)

# Celery configuration
celery_app.conf.update(
    task_track_started=True,
    result_serializer="json",
    accept_content=["json"],
    task_serializer="json",
)


@celery_app.task(bind=True)
def process_pdf_async(self, pdf_path: str, document_id: str):
    """
    Process an uploaded PDF in the background.

    Pipeline:
    PDF -> Pages -> Chunks -> Embeddings -> ChromaDB
    """

    try:
        # Step 1: Report that processing has started
        self.update_state(
            state="PROCESSING",
            meta={"status": "Extracting PDF text..."},
        )

        # Step 2: Extract text page by page
        pages = extract_pdf_pages(pdf_path)

        # Step 3: Create semantic chunks
        self.update_state(
            state="PROCESSING",
            meta={"status": "Creating text chunks..."},
        )

        chunks = create_semantic_chunks(pages)

        # Step 4: Generate embeddings
        self.update_state(
            state="PROCESSING",
            meta={"status": "Generating embeddings..."},
        )

        embedded_chunks = generate_embeddings(chunks)

        # Step 5: Index chunks in ChromaDB
        self.update_state(
            state="PROCESSING",
            meta={"status": "Indexing document..."},
        )

        index_chunks_to_db(
            embedded_chunks,
            document_id=document_id,
        )

        # Return a result that Redis can store as JSON
        return {
            "status": "success",
            "document_id": document_id,
            "total_pages": len(pages),
            "total_chunks": len(embedded_chunks),
            "message": "PDF processed and indexed successfully.",
        }

    except Exception as error:
        # Celery will record this task as FAILURE.
        raise error
