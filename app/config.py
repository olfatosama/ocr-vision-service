"""
Configuration settings for the OCR service.
"""

import os


class Config:
    """Application configuration."""
    
    # API Configuration
    API_TITLE = "OCR + Vision Vector Service API"
    API_DESCRIPTION = "Multimodal document processing with intelligent image understanding"
    API_VERSION = "2.0.0"
    
    # Server Configuration
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 8000))
    TIMEOUT_KEEP_ALIVE = int(os.getenv("TIMEOUT_KEEP_ALIVE", 120))
    
    # Database Configuration
    DB_PATH = os.getenv("DB_PATH", "./chroma_db")
    COLLECTION_NAME = "ocr_vision_documents"
    
    # Model Configuration
    LAZY_LOAD_MODELS = os.getenv("LAZY_LOAD_MODELS", "false").lower() == "true"
    
    # Authentication
    API_TOKEN = os.getenv("API_TOKEN", "your-secret-token-here")
    
    # File Limits
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    
    # Supported file types
    ALLOWED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp']
    ALLOWED_PDF_EXTENSIONS = ['.pdf']
    ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS + ALLOWED_PDF_EXTENSIONS
    
    # Language support
    SUPPORTED_LANGUAGES = ['ar', 'en']
    
    # Output formats
    OUTPUT_FORMATS = ['text', 'json']

