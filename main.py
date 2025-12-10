"""
Main entry point for OCR + Vision Vector Service API.

This is the application entry point. Run with:
    python main.py
"""

import uvicorn
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Config
from app.routes import router
from app.ocr_service import OCRVisionService


# Initialize service
service = OCRVisionService(lazy_load_models=Config.LAZY_LOAD_MODELS)

# Set service for dependency injection
from app.routes import set_service
set_service(service)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown events."""
    # Startup
    if not Config.LAZY_LOAD_MODELS:
        print("🔄 Pre-warming models on startup...")
        service.preload_models()
    else:
        print("ℹ️  Models will load on first use (lazy loading enabled)")
    
    yield
    
    # Shutdown (if needed)
    pass


# Create FastAPI app
app = FastAPI(
    title=Config.API_TITLE,
    description=Config.API_DESCRIPTION,
    version=Config.API_VERSION,
    lifespan=lifespan
)

# Add CORS middleware (optional, configure as needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router)


def main():
    """Run the application."""
    print("=" * 70)
    print("🚀 Starting OCR + Vision Vector Service API")
    print("=" * 70)
    print(f"📍 API Documentation: http://localhost:{Config.PORT}/docs")
    print(f"📍 Health Check: http://localhost:{Config.PORT}/")
    print("=" * 70)
    print("⚙️  Features:")
    print("   - OCR text extraction")
    print("   - Intelligent image classification")
    print("   - Multimodal embeddings (text + vision)")
    print("   - Dynamic fusion weights")
    print("=" * 70)
    
    uvicorn.run(
        app,
        host=Config.HOST,
        port=Config.PORT,
        timeout_keep_alive=Config.TIMEOUT_KEEP_ALIVE
    )


if __name__ == "__main__":
    main()

