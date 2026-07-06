"""Pydantic models used for API request/response validation."""
from typing import List, Optional
from pydantic import BaseModel


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    confidence: float
    escalated: bool
    sources: List[int] = []


class DocumentOut(BaseModel):
    id: int
    filename: str
    chunk_count: int

    class Config:
        from_attributes = True


class EscalationOut(BaseModel):
    id: int
    session_id: str
    query: str
    resolved: str

    class Config:
        from_attributes = True


class MessageOut(BaseModel):
    role: str
    content: str
    confidence: Optional[float] = None

    class Config:
        from_attributes = True
