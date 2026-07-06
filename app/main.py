"""
AI-Powered Customer Support Assistant
Main FastAPI application entry point.
"""
import logging
import os
import shutil
import uuid
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session

from app.database import Base, engine, get_db, Document, Chunk, Conversation, Message, Escalation
from app.document_loader import load_text, chunk_text
from app.retriever import Retriever, generate_answer
from app import schemas

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("support_assistant")

app = FastAPI(
    title="AI-Powered Customer Support Assistant",
    description="Upload company docs/FAQs and get an assistant that answers "
                "questions using that knowledge base, with context-aware "
                "conversations and automatic escalation for unknown queries.",
    version="1.0.0",
)

Base.metadata.create_all(bind=engine)

UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/", tags=["Health"])
def health_check():
    return {"status": "ok", "message": "Customer Support Assistant API is running"}


# ---------------------------------------------------------------------------
# Knowledge base management
# ---------------------------------------------------------------------------
@app.post("/upload-docs/", response_model=List[schemas.DocumentOut], tags=["Knowledge Base"])
async def upload_docs(
    files: List[UploadFile] = File(..., description="PDF, DOCX, or TXT files"),
    db: Session = Depends(get_db),
):
    """Upload one or more documents into the knowledge base."""
    results = []

    for uploaded_file in files:
        ext = os.path.splitext(uploaded_file.filename)[1].lower()
        if ext not in [".pdf", ".docx", ".txt"]:
            logger.warning(f"Skipping unsupported file: {uploaded_file.filename}")
            continue

        unique_name = f"{uuid.uuid4().hex}{ext}"
        file_path = os.path.join(UPLOAD_DIR, unique_name)
        try:
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(uploaded_file.file, buffer)
        except Exception as exc:
            logger.exception(f"Failed to save {uploaded_file.filename}: {exc}")
            raise HTTPException(status_code=500, detail=f"Could not save {uploaded_file.filename}")

        try:
            raw_text = load_text(file_path)
            text_chunks = chunk_text(raw_text)
        except Exception as exc:
            logger.exception(f"Failed to process {uploaded_file.filename}: {exc}")
            continue

        if not text_chunks:
            logger.warning(f"No extractable text in {uploaded_file.filename}")
            continue

        document = Document(filename=uploaded_file.filename)
        db.add(document)
        db.commit()
        db.refresh(document)

        for chunk in text_chunks:
            db.add(Chunk(document_id=document.id, text=chunk))
        db.commit()

        results.append(schemas.DocumentOut(
            id=document.id,
            filename=document.filename,
            chunk_count=len(text_chunks),
        ))

    if not results:
        raise HTTPException(status_code=400, detail="No valid documents were processed.")

    return results


@app.get("/documents/", response_model=List[schemas.DocumentOut], tags=["Knowledge Base"])
def list_documents(db: Session = Depends(get_db)):
    """List all documents currently indexed in the knowledge base."""
    documents = db.query(Document).all()
    return [
        schemas.DocumentOut(id=d.id, filename=d.filename, chunk_count=len(d.chunks))
        for d in documents
    ]


@app.delete("/documents/{document_id}", tags=["Knowledge Base"])
def delete_document(document_id: int, db: Session = Depends(get_db)):
    """Remove a document (and its chunks) from the knowledge base."""
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    db.delete(document)
    db.commit()
    return {"message": f"Document {document_id} deleted"}


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
def _build_retriever(db: Session) -> Retriever:
    chunks = db.query(Chunk).all()
    return Retriever([(c.id, c.text) for c in chunks])


def _get_or_create_conversation(db: Session, session_id: str) -> Conversation:
    conversation = db.query(Conversation).filter(Conversation.session_id == session_id).first()
    if not conversation:
        conversation = Conversation(session_id=session_id)
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
    return conversation


@app.post("/chat/", response_model=schemas.ChatResponse, tags=["Chat"])
def chat(request: schemas.ChatRequest, db: Session = Depends(get_db)):
    """
    Send a message to the assistant. Uses the knowledge base to answer,
    maintains conversation history per session_id, and escalates queries
    it can't confidently answer.
    """
    conversation = _get_or_create_conversation(db, request.session_id)

    # Save the user's message
    db.add(Message(conversation_id=conversation.id, role="user", content=request.message))
    db.commit()

    retriever = _build_retriever(db)
    if not retriever.chunk_texts:
        raise HTTPException(
            status_code=400,
            detail="Knowledge base is empty. Upload documents via /upload-docs/ first.",
        )

    retrieved = retriever.search(request.message)
    result = generate_answer(request.message, retrieved)

    # Save the assistant's reply
    db.add(Message(
        conversation_id=conversation.id,
        role="assistant",
        content=result["answer"],
        confidence=result["confidence"],
    ))
    db.commit()

    if result["escalate"]:
        db.add(Escalation(session_id=request.session_id, query=request.message))
        db.commit()
        logger.info(f"Escalated query from session {request.session_id}: {request.message}")

    return schemas.ChatResponse(
        session_id=request.session_id,
        answer=result["answer"],
        confidence=result["confidence"],
        escalated=result["escalate"],
        sources=result["sources"],
    )


@app.get("/conversations/{session_id}/history", response_model=List[schemas.MessageOut], tags=["Chat"])
def get_history(session_id: str, db: Session = Depends(get_db)):
    """Retrieve the full message history for a conversation session."""
    conversation = db.query(Conversation).filter(Conversation.session_id == session_id).first()
    if not conversation:
        raise HTTPException(status_code=404, detail="Session not found")
    return conversation.messages


# ---------------------------------------------------------------------------
# Escalations (for human agents)
# ---------------------------------------------------------------------------
@app.get("/escalations/", response_model=List[schemas.EscalationOut], tags=["Escalations"])
def list_escalations(db: Session = Depends(get_db)):
    """List all queries the assistant couldn't answer, for human follow-up."""
    return db.query(Escalation).order_by(Escalation.created_at.desc()).all()


@app.post("/escalations/{escalation_id}/resolve", tags=["Escalations"])
def resolve_escalation(escalation_id: int, db: Session = Depends(get_db)):
    """Mark an escalation as resolved by a human agent."""
    escalation = db.query(Escalation).filter(Escalation.id == escalation_id).first()
    if not escalation:
        raise HTTPException(status_code=404, detail="Escalation not found")
    escalation.resolved = "resolved"
    db.commit()
    return {"message": f"Escalation {escalation_id} marked as resolved"}
