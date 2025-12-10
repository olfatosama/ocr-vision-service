---
title: OCR + Vision Vector Service
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
license: mit
---

# OCR + Vision Vector Service

A production-ready OCR service with intelligent image understanding, multimodal embeddings, and vector search capabilities.

## Features

- 📄 **OCR Text Extraction**: Extract text from images and PDFs (supports Arabic and English)
- 🖼️ **Image Classification**: Intelligent image understanding using CLIP models
- 🔍 **Multimodal Embeddings**: Combined text and vision embeddings for semantic search
- 📊 **Vector Search**: Fast similarity search across processed documents
- 🚀 **FastAPI API**: RESTful API with automatic documentation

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

## Environment Variables

You can configure the service using environment variables in the Hugging Face Spaces settings:

- `API_TOKEN`: Bearer token for `/v1/extract` endpoint (default: "your-secret-token-here")
- `LAZY_LOAD_MODELS`: Load models on startup (false) or first use (true) (default: true)
- `DB_PATH`: ChromaDB storage path (default: "/app/chroma_db")
- `MAX_FILE_SIZE`: Maximum file size in bytes (default: 10485760 = 10MB)

## Usage

1. Visit the Space URL to access the API
2. Check the `/docs` endpoint for interactive API documentation
3. Use the `/v1/extract` endpoint for simple OCR extraction
4. Use the `/api/v1/process` endpoint for full document processing with embeddings

## Supported File Types

- Images: `.jpg`, `.jpeg`, `.png`, `.gif`, `.bmp`, `.tiff`, `.tif`, `.webp`
- Documents: `.pdf`

## Supported Languages

- Arabic (`ar`)
- English (`en`)

## API Documentation

Visit `/docs` for interactive Swagger documentation or `/redoc` for ReDoc documentation.

