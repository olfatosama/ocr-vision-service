"""
Pydantic models for API request/response schemas.
"""

from pydantic import BaseModel
from typing import Optional, List


class SearchRequest(BaseModel):
    """Request model for document search."""
    query: str
    n_results: int = 5


class SearchResult(BaseModel):
    """Response model for search results."""
    text: str
    filename: str
    page_number: int
    document_id: str
    similarity_score: float
    content_type: str  # 'text', 'image', 'mixed'
    image_type: Optional[str] = None


class ProcessResponse(BaseModel):
    """Response model for document processing."""
    success: bool
    message: str
    document_id: str
    filename: str
    total_chunks: int
    total_characters: int
    total_images: int
    processing_time: float


class DocumentInfo(BaseModel):
    """Model for document information."""
    document_id: str
    filename: str
    total_chunks: int
    total_images: int


class DeleteResponse(BaseModel):
    """Response model for document deletion."""
    success: bool
    message: str
    chunks_deleted: int

