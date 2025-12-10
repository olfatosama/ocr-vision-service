"""
OCR and Vision Vector Service - Core service for document processing.
"""

import os
import io
import hashlib
import pytesseract
from datetime import datetime
from PIL import Image
import fitz  # PyMuPDF
import chromadb

from app.embedders import MultimodalEmbedder
from app.config import Config


class OCRVisionService:
    """Enhanced service with OCR and vision capabilities."""
    
    def __init__(self, db_path=None, lazy_load_models=None):
        """
        Initialize OCR Vision Service.
        
        Args:
            db_path: Path to ChromaDB storage (defaults to Config.DB_PATH)
            lazy_load_models: If True, models load on first use (defaults to Config.LAZY_LOAD_MODELS)
        """
        db_path = db_path or Config.DB_PATH
        lazy_load_models = lazy_load_models if lazy_load_models is not None else Config.LAZY_LOAD_MODELS
        
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name=Config.COLLECTION_NAME,
            metadata={"description": "Multimodal OCR + Vision embeddings"}
        )
        
        # Initialize multimodal embedder (with optional lazy loading)
        self.embedder = MultimodalEmbedder(lazy_load=lazy_load_models)
    
    def preload_models(self):
        """Preload all models (useful for pre-warming in production)."""
        print("🔄 Preloading models...")
        self.embedder._load_all_models()
        print("✅ Models preloaded and ready")
    
    def extract_text_from_image(self, image_path, language=None):
        """Extract text from image files."""
        img = Image.open(image_path)
        
        # Configure language for pytesseract
        lang_config = None
        if language:
            # Map language codes: ar -> ara, en -> eng
            lang_map = {'ar': 'ara', 'en': 'eng', 'ara': 'ara', 'eng': 'eng'}
            lang_code = lang_map.get(language.lower(), language.lower())
            lang_config = f'-l {lang_code}'
        
        text = pytesseract.image_to_string(img, config=lang_config)
        return text.strip(), img
    
    def extract_text_simple(self, file_path, language=None):
        """
        Simple OCR extraction without vision models (for /v1/extract endpoint).
        Returns text and confidence score.
        """
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext in Config.ALLOWED_IMAGE_EXTENSIONS:
            text, img = self.extract_text_from_image(file_path, language)
            # Get confidence from pytesseract
            try:
                data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                avg_confidence = sum(confidences) / len(confidences) / 100.0 if confidences else 0.5
            except:
                avg_confidence = 0.5
            
            # Detect language if not provided
            detected_lang = language or 'en'  # Simple default, could use langdetect
            
            return {
                'text': text,
                'confidence': round(avg_confidence, 2),
                'language': detected_lang
            }
        elif ext in Config.ALLOWED_PDF_EXTENSIONS:
            # Extract from PDF
            pages = self.extract_text_from_pdf(file_path, language)
            all_text = '\n\n'.join([page['text'] for page in pages])
            
            # Calculate average confidence (simplified)
            avg_confidence = 0.85  # PDF OCR typically has good confidence
            
            detected_lang = language or 'en'
            
            return {
                'text': all_text,
                'confidence': avg_confidence,
                'language': detected_lang
            }
        else:
            raise ValueError(f"Unsupported file format: {ext}")
    
    def extract_images_from_pdf(self, pdf_path):
        """Extract embedded images from PDF."""
        doc = fitz.open(pdf_path)
        images = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images()
            
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                
                # Convert to PIL Image
                image = Image.open(io.BytesIO(image_bytes))
                
                images.append({
                    'page_number': page_num + 1,
                    'image': image,
                    'image_index': img_index
                })
        
        doc.close()
        return images
    
    def extract_text_from_pdf(self, pdf_path, language=None):
        """Extract text from PDF files using PyMuPDF to render pages as images, then OCR."""
        doc = fitz.open(pdf_path)
        pages = []
        
        # Configure language for pytesseract
        lang_config = None
        if language:
            lang_map = {'ar': 'ara', 'en': 'eng', 'ara': 'ara', 'eng': 'eng'}
            lang_code = lang_map.get(language.lower(), language.lower())
            lang_config = f'-l {lang_code}'
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Render page as image (similar to pdf2image)
            # Use a high DPI for better OCR accuracy
            mat = fitz.Matrix(2.0, 2.0)  # 2x zoom = ~144 DPI
            pix = page.get_pixmap(matrix=mat)
            
            # Convert to PIL Image
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Extract text using OCR
            page_text = pytesseract.image_to_string(img, config=lang_config)
            pages.append({
                'page_number': page_num + 1,
                'text': page_text.strip(),
                'page_image': img
            })
        
        doc.close()
        return pages
    
    def chunk_text(self, text, chunk_size=500, overlap=50):
        """Split text into overlapping chunks."""
        if not text or len(text) == 0:
            return []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end].strip()
            
            if chunk:
                chunks.append(chunk)
            
            start += chunk_size - overlap
        
        return chunks
    
    def generate_document_id(self, filename):
        """Generate unique document ID."""
        content = f"{filename}_{datetime.now().isoformat()}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def process_and_store(self, file_path, filename):
        """Process file with OCR, vision, and store multimodal embeddings."""
        ext = os.path.splitext(filename)[1].lower()
        
        doc_id = self.generate_document_id(filename)
        total_images_processed = 0
        
        # Process based on file type
        if ext in Config.ALLOWED_IMAGE_EXTENSIONS:
            # Single image file
            text, image = self.extract_text_from_image(file_path)
            
            # Process image with vision models
            image_result = self.embedder.process_image(image)
            
            # Store as mixed content (text + image)
            combined_text = f"{text}\n\n[Image Description: {image_result['caption']}]"
            
            self._store_chunk(
                chunk=combined_text,
                embedding=image_result['embedding'],
                doc_id=doc_id,
                filename=filename,
                chunk_id=0,
                page_number=1,
                content_type='mixed',
                image_type=image_result['image_type'],
                fusion_weight=image_result['fusion_weight']
            )
            
            return {
                'document_id': doc_id,
                'filename': filename,
                'total_chunks': 1,
                'total_characters': len(text),
                'total_images': 1
            }
        
        elif ext in Config.ALLOWED_PDF_EXTENSIONS:
            # Extract text pages
            pages = self.extract_text_from_pdf(file_path)
            
            # Extract embedded images
            embedded_images = self.extract_images_from_pdf(file_path)
            
            total_chunks = 0
            total_chars = 0
            
            # Process text from each page
            for page in pages:
                page_text = page['text']
                page_num = page['page_number']
                
                if page_text:
                    chunks = self.chunk_text(page_text)
                    
                    for i, chunk in enumerate(chunks):
                        # Generate text embedding
                        text_embedding = self.embedder.text_model.encode(chunk)
                        
                        self._store_chunk(
                            chunk=chunk,
                            embedding=text_embedding.tolist(),
                            doc_id=doc_id,
                            filename=filename,
                            chunk_id=total_chunks + i,
                            page_number=page_num,
                            content_type='text'
                        )
                    
                    total_chunks += len(chunks)
                    total_chars += len(page_text)
            
            # Process embedded images
            for img_data in embedded_images:
                image = img_data['image']
                page_num = img_data['page_number']
                
                # Process image with vision models
                image_result = self.embedder.process_image(image)
                
                # Store image embedding
                self._store_chunk(
                    chunk=f"[Embedded Image: {image_result['caption']}]",
                    embedding=image_result['embedding'],
                    doc_id=doc_id,
                    filename=filename,
                    chunk_id=total_chunks,
                    page_number=page_num,
                    content_type='image',
                    image_type=image_result['image_type'],
                    fusion_weight=image_result['fusion_weight']
                )
                
                total_chunks += 1
                total_images_processed += 1
            
            return {
                'document_id': doc_id,
                'filename': filename,
                'total_chunks': total_chunks,
                'total_characters': total_chars,
                'total_images': total_images_processed
            }
        
        else:
            raise ValueError(f"Unsupported file format: {ext}")
    
    def _store_chunk(self, chunk, embedding, doc_id, filename, chunk_id, page_number, 
                     content_type='text', image_type=None, fusion_weight=None):
        """Store a chunk with its embedding."""
        if not chunk:
            return
        
        chunk_unique_id = f"{doc_id}_chunk_{chunk_id}"
        
        metadata = {
            'document_id': str(doc_id),
            'filename': str(filename),
            'chunk_id': int(chunk_id),
            'page_number': int(page_number),
            'content_type': str(content_type),
            'timestamp': str(datetime.now().isoformat())
        }
        
        if image_type:
            metadata['image_type'] = str(image_type)
            metadata['fusion_weight'] = float(fusion_weight)
        
        try:
            self.collection.add(
                embeddings=[embedding],
                documents=[chunk],
                ids=[chunk_unique_id],
                metadatas=[metadata]
            )
        except Exception as e:
            # If dimension mismatch, recreate collection and retry
            if "dimension" in str(e).lower() or "embedding" in str(e).lower():
                print(f"⚠️  Dimension mismatch detected. Recreating collection...")
                try:
                    self.client.delete_collection(name=Config.COLLECTION_NAME)
                except:
                    pass
                self.collection = self.client.create_collection(
                    name=Config.COLLECTION_NAME,
                    metadata={"description": "Multimodal OCR + Vision embeddings"}
                )
                # Retry adding
                self.collection.add(
                    embeddings=[embedding],
                    documents=[chunk],
                    ids=[chunk_unique_id],
                    metadatas=[metadata]
                )
            else:
                raise
    
    def search(self, query, n_results=5):
        """Search using text query across multimodal embeddings."""
        # Generate query embedding
        query_embedding = self.embedder.text_model.encode(query).tolist()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        formatted_results = []
        for i in range(len(results['ids'][0])):
            metadata = results['metadatas'][0][i]
            formatted_results.append({
                'text': results['documents'][0][i],
                'filename': metadata['filename'],
                'page_number': metadata['page_number'],
                'document_id': metadata['document_id'],
                'content_type': metadata['content_type'],
                'image_type': metadata.get('image_type'),
                'similarity_score': float(1 - results['distances'][0][i])
            })
        
        return formatted_results
    
    def list_documents(self):
        """List all stored documents."""
        all_data = self.collection.get()
        
        docs = {}
        for metadata in all_data['metadatas']:
            doc_id = metadata['document_id']
            if doc_id not in docs:
                docs[doc_id] = {
                    'document_id': doc_id,
                    'filename': metadata['filename'],
                    'total_chunks': 0,
                    'total_images': 0
                }
            docs[doc_id]['total_chunks'] += 1
            if metadata.get('content_type') == 'image':
                docs[doc_id]['total_images'] += 1
        
        return list(docs.values())
    
    def get_document_info(self, document_id):
        """Get document information."""
        results = self.collection.get(
            where={"document_id": document_id}
        )
        
        if not results['ids']:
            return None
        
        total_images = sum(1 for m in results['metadatas'] if m.get('content_type') == 'image')
        
        return {
            'document_id': document_id,
            'filename': results['metadatas'][0]['filename'],
            'total_chunks': len(results['ids']),
            'total_images': total_images
        }
    
    def delete_document(self, document_id):
        """Delete all chunks for a document."""
        results = self.collection.get(
            where={"document_id": document_id}
        )
        
        if results['ids']:
            self.collection.delete(ids=results['ids'])
            return len(results['ids'])
        
        return 0

