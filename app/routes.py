"""
API routes for OCR and Vision Vector Service.
"""

import os
import tempfile
import traceback
import logging
from datetime import datetime
from typing import Optional, List
from fastapi import APIRouter, File, UploadFile, HTTPException, Form, Depends
from fastapi.responses import JSONResponse, PlainTextResponse

from app.models import (
    SearchRequest, SearchResult, ProcessResponse,
    DocumentInfo, DeleteResponse
)
from app.config import Config
from app.auth import verify_token
from app.ocr_service import OCRVisionService


router = APIRouter()

# Service instance (will be set by main.py)
_service_instance: OCRVisionService = None


def set_service(service: OCRVisionService):
    """Set the service instance for dependency injection."""
    global _service_instance
    _service_instance = service


def get_service() -> OCRVisionService:
    """Dependency to get OCR service instance."""
    if _service_instance is None:
        raise RuntimeError("Service not initialized. Call set_service() first.")
    return _service_instance


@router.get("/")
def root(service: OCRVisionService = Depends(get_service)):
    """Health check endpoint."""
    models_loaded = service.embedder._models_loaded
    return {
        "service": "OCR + Vision Vector Service",
        "status": "running",
        "version": Config.API_VERSION,
        "features": ["OCR", "Image Classification", "Multimodal Embeddings"],
        "models_loaded": models_loaded
    }


@router.post("/api/v1/preload")
async def preload_models(service: OCRVisionService = Depends(get_service)):
    """Pre-warm models endpoint (useful for production deployments)."""
    try:
        service.preload_models()
        return {"status": "success", "message": "Models preloaded successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preload error: {str(e)}")


@router.post("/v1/extract")
async def extract_text(
    image: Optional[UploadFile] = File(None, description="Image or PDF file"),
    file: Optional[UploadFile] = File(None, description="Image or PDF file (alternative to 'image')"),
    language: Optional[str] = Form(None, description="Language code: ar or en"),
    output_format: Optional[str] = Form("json", description="Output format: text or json"),
    token: str = Depends(verify_token),
    service: OCRVisionService = Depends(get_service)
):
    """
    Extract text from image or PDF file.
    
    API Endpoint: /v1/extract
    - Supports: JPEG, PNG, GIF, BMP, TIFF, WEBP, PDF
    - Max file size: 10MB
    - Timeout: 120 seconds
    """
    # Check that at least one file parameter is provided
    if not image and not file:
        raise HTTPException(status_code=400, detail="Either 'image' or 'file' parameter is required")
    
    # Use the provided file (prefer 'image' over 'file' if both provided)
    upload_file = image if (image and image.filename) else (file if (file and file.filename) else None)
    
    if not upload_file or not upload_file.filename:
        raise HTTPException(status_code=400, detail="Valid file is required")
    
    # Validate file size
    content = await upload_file.read()
    if len(content) > Config.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File size exceeds maximum allowed size of 10MB. Got {len(content) / 1024 / 1024:.2f}MB"
        )
    
    # Validate language parameter
    if language and language.lower() not in Config.SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Language must be one of: {', '.join(Config.SUPPORTED_LANGUAGES)}"
        )
    
    # Validate output format
    if output_format and output_format.lower() not in Config.OUTPUT_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Output format must be one of: {', '.join(Config.OUTPUT_FORMATS)}"
        )
    
    # Validate file type
    file_ext = os.path.splitext(upload_file.filename)[1].lower()
    if file_ext not in Config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Supported: {', '.join(Config.ALLOWED_EXTENSIONS)}"
        )
    
    temp_file = None
    try:
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp:
            temp.write(content)
            temp_file = temp.name
        
        # Extract text
        result = service.extract_text_simple(temp_file, language)
        
        # Format response based on output_format
        if output_format and output_format.lower() == 'text':
            return PlainTextResponse(content=result['text'])
        else:
            return JSONResponse(content={
                "text": result['text'],
                "confidence": result['confidence'],
                "language": result['language']
            })
    
    except Exception as e:
        error_traceback = traceback.format_exc()
        print(f"\n❌ ERROR: {str(e)}")
        print(f"Full traceback:\n{error_traceback}")
        logging.error(f"Extraction error: {str(e)}\n{error_traceback}")
        raise HTTPException(status_code=500, detail=f"Extraction error: {str(e)}")
    
    finally:
        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)


@router.post("/api/v1/process", response_model=ProcessResponse)
async def process_document(
    file: UploadFile = File(...),
    service: OCRVisionService = Depends(get_service)
):
    """Process document with OCR and vision models."""
    start_time = datetime.now()
    
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in Config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}"
        )
    
    temp_file = None
    try:
        # Read file content
        content = await file.read()
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as temp:
            temp.write(content)
            temp_file = temp.name
        
        result = service.process_and_store(temp_file, file.filename)
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return ProcessResponse(
            success=True,
            message="Document processed with OCR and vision models",
            document_id=result['document_id'],
            filename=result['filename'],
            total_chunks=result['total_chunks'],
            total_characters=result['total_characters'],
            total_images=result['total_images'],
            processing_time=processing_time
        )
    
    except Exception as e:
        error_traceback = traceback.format_exc()
        print(f"\n❌ ERROR: {str(e)}")
        print(f"Full traceback:\n{error_traceback}")
        logging.error(f"Processing error: {str(e)}\n{error_traceback}")
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
    
    finally:
        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)


@router.post("/api/v1/search", response_model=List[SearchResult])
async def search_documents(
    request: SearchRequest,
    service: OCRVisionService = Depends(get_service)
):
    """Search documents using multimodal embeddings."""
    try:
        results = service.search(request.query, request.n_results)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")


@router.get("/api/v1/documents", response_model=List[DocumentInfo])
async def list_documents(service: OCRVisionService = Depends(get_service)):
    """List all stored documents."""
    try:
        documents = service.list_documents()
        return documents
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@router.get("/api/v1/documents/{document_id}", response_model=DocumentInfo)
async def get_document(
    document_id: str,
    service: OCRVisionService = Depends(get_service)
):
    """Get document information."""
    try:
        info = service.get_document_info(document_id)
        if not info:
            raise HTTPException(status_code=404, detail="Document not found")
        return info
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@router.delete("/api/v1/documents/{document_id}", response_model=DeleteResponse)
async def delete_document(
    document_id: str,
    service: OCRVisionService = Depends(get_service)
):
    """Delete a document."""
    try:
        chunks_deleted = service.delete_document(document_id)
        if chunks_deleted == 0:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return DeleteResponse(
            success=True,
            message="Document deleted successfully",
            chunks_deleted=chunks_deleted
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

