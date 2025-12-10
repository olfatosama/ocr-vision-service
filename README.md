# OCR + Vision Vector Service

A production-ready OCR service with intelligent image understanding, multimodal embeddings, and vector search capabilities.

## Project Structure

```
ocr2/
├── app/                    # Application package
│   ├── __init__.py         # Package initialization
│   ├── models.py           # Pydantic request/response models
│   ├── config.py           # Configuration settings
│   ├── auth.py             # Authentication utilities
│   ├── classifiers.py     # Image classification logic
│   ├── embedders.py        # Multimodal embedding generation
│   ├── ocr_service.py      # Core OCR and document processing service
│   └── routes.py           # FastAPI route handlers
├── main.py                 # Application entry point
├── ocr.py                  # Legacy file (for backward compatibility)
├── client.py               # Client library for API interaction
└── requirements.txt        # Python dependencies
```

## Architecture

### Module Responsibilities

- **`app/models.py`**: Pydantic models for API schemas
- **`app/config.py`**: Centralized configuration management
- **`app/auth.py`**: Bearer token authentication
- **`app/classifiers.py`**: CLIP-based image classification
- **`app/embedders.py`**: Multimodal embedding generation and fusion
- **`app/ocr_service.py`**: Core business logic for OCR and document processing
- **`app/routes.py`**: API endpoint definitions
- **`main.py`**: Application initialization and server startup

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Running the Service

```bash
# Standard startup (models load immediately)
python main.py

# Fast startup with lazy loading
export LAZY_LOAD_MODELS=true
python main.py
```

### Environment Variables

```bash
# API Configuration
API_TOKEN=your-secret-token-here        # Bearer token for /v1/extract endpoint
HOST=0.0.0.0                            # Server host
PORT=8000                               # Server port

# Model Configuration
LAZY_LOAD_MODELS=false                  # Load models on startup (false) or first use (true)

# Database Configuration
DB_PATH=./chroma_db                     # ChromaDB storage path
```

## API Endpoints

### Health Check
```
GET /
```

### Extract Text (Simple OCR)
```
POST /v1/extract
Authorization: Bearer <token>
Content-Type: multipart/form-data

Parameters:
- image/file: Image or PDF file
- language: ar or en (optional)
- output_format: text or json (optional, default: json)
```

### Process Document (Full Pipeline)
```
POST /api/v1/process
Content-Type: multipart/form-data

Parameters:
- file: Image or PDF file
```

### Search Documents
```
POST /api/v1/search
Content-Type: application/json

Body:
{
  "query": "search text",
  "n_results": 5
}
```

### List Documents
```
GET /api/v1/documents
```

### Get Document Info
```
GET /api/v1/documents/{document_id}
```

### Delete Document
```
DELETE /api/v1/documents/{document_id}
```

### Preload Models
```
POST /api/v1/preload
```

## Development

### Code Organization

The codebase follows a clean architecture pattern:

1. **Separation of Concerns**: Each module has a single responsibility
2. **Dependency Injection**: Services are injected via FastAPI dependencies
3. **Configuration Management**: All settings centralized in `app/config.py`
4. **Type Safety**: Pydantic models for request/response validation

### Adding New Features

1. **New Models**: Add to `app/models.py`
2. **New Routes**: Add to `app/routes.py`
3. **New Business Logic**: Add to `app/ocr_service.py` or create new service module
4. **Configuration**: Add to `app/config.py`

## Testing

```bash
# Test health endpoint
curl http://localhost:8000/

# Test extraction endpoint
curl -X POST "http://localhost:8000/v1/extract" \
  -H "Authorization: Bearer your-secret-token-here" \
  -F "image=@test.jpg" \
  -F "language=en" \
  -F "output_format=json"
```

## Production Deployment

See deployment strategies in the code comments or use the lazy loading feature:

```bash
# Set environment variables
export LAZY_LOAD_MODELS=true
export API_TOKEN=your-production-token

# Start server
python main.py

# Pre-warm models (optional)
curl -X POST http://localhost:8000/api/v1/preload
```

## License

[Your License Here]

