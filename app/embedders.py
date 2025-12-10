"""
Multimodal embedding generation and fusion.
"""

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import BlipProcessor, BlipForConditionalGeneration, CLIPProcessor, CLIPModel

from app.classifiers import ImageClassifier


class MultimodalEmbedder:
    """Generates and fuses text + image embeddings with intelligent weighting."""
    
    def __init__(self, lazy_load=False):
        """
        Initialize embedder.
        
        Args:
            lazy_load: If True, models load on first use. If False, load immediately.
        """
        self.lazy_load = lazy_load
        self._text_model = None
        self._blip_processor = None
        self._blip_model = None
        self._clip_processor = None
        self._clip_model = None
        self._classifier = None
        self._models_loaded = False
        
        if not lazy_load:
            self._load_all_models()
    
    def _load_all_models(self):
        """Load all models (called on startup or first use)."""
        if self._models_loaded:
            return
        
        print("🔄 Loading models (this may take a moment)...")
        
        # Text embeddings
        self._text_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Image caption generation (BLIP)
        self._blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self._blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        
        # Image classification (CLIP)
        self._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        
        # Image classifier
        self._classifier = ImageClassifier(self._clip_model, self._clip_processor)
        
        self._models_loaded = True
        print("✅ All models loaded successfully")
    
    @property
    def text_model(self):
        """Lazy load text model."""
        if self._text_model is None:
            self._load_all_models()
        return self._text_model
    
    @property
    def blip_processor(self):
        """Lazy load BLIP processor."""
        if self._blip_processor is None:
            self._load_all_models()
        return self._blip_processor
    
    @property
    def blip_model(self):
        """Lazy load BLIP model."""
        if self._blip_model is None:
            self._load_all_models()
        return self._blip_model
    
    @property
    def clip_processor(self):
        """Lazy load CLIP processor."""
        if self._clip_processor is None:
            self._load_all_models()
        return self._clip_processor
    
    @property
    def clip_model(self):
        """Lazy load CLIP model."""
        if self._clip_model is None:
            self._load_all_models()
        return self._clip_model
    
    @property
    def classifier(self):
        """Lazy load classifier."""
        if self._classifier is None:
            self._load_all_models()
        return self._classifier
    
    def generate_image_caption(self, image):
        """Generate descriptive caption for image using BLIP."""
        inputs = self.blip_processor(image, return_tensors="pt")
        
        with torch.no_grad():
            out = self.blip_model.generate(**inputs, max_length=100)
        
        caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
        return caption
    
    def get_image_embedding(self, image):
        """Get CLIP image embedding."""
        inputs = self.clip_processor(images=image, return_tensors="pt")
        
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(**inputs)
        
        # Normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features[0].numpy()
    
    def fuse_embeddings(self, text_embedding, image_embedding, fusion_weight):
        """
        Fuse text and image embeddings with dynamic weighting.
        
        Args:
            text_embedding: Text embedding vector
            image_embedding: Image embedding vector
            fusion_weight: Weight for text (0-1), image gets (1 - weight)
            
        Returns:
            Fused embedding vector
        """
        # Normalize embeddings
        text_norm = text_embedding / np.linalg.norm(text_embedding)
        image_norm = image_embedding / np.linalg.norm(image_embedding)
        
        # Dynamic fusion based on image type
        fused = (fusion_weight * text_norm + (1 - fusion_weight) * image_norm)
        
        # Normalize final embedding
        fused = fused / np.linalg.norm(fused)
        
        return fused
    
    def process_image(self, image):
        """
        Process image: classify, caption, embed, and fuse.
        
        Returns:
            dict with caption, embedding, image_type, confidence, fusion_weight
        """
        # Classify image type
        image_type, confidence, fusion_weight = self.classifier.classify(image)
        
        # Generate caption
        caption = self.generate_image_caption(image)
        
        # Get embeddings
        text_embedding = self.text_model.encode(caption)  # 384 dimensions
        image_embedding = self.get_image_embedding(image)  # 512 dimensions
        
        # Project image embedding to match text embedding dimension (384)
        if len(image_embedding) > len(text_embedding):
            target_dim = len(text_embedding)
            source_dim = len(image_embedding)
            step = source_dim / target_dim
            indices = [int(i * step) for i in range(target_dim)]
            image_projected = image_embedding[indices]
            # Renormalize to preserve magnitude
            image_projected = image_projected / np.linalg.norm(image_projected) * np.linalg.norm(image_embedding)
        elif len(image_embedding) < len(text_embedding):
            # Pad if needed (shouldn't happen with CLIP)
            image_projected = np.pad(image_embedding, (0, len(text_embedding) - len(image_embedding)))
        else:
            image_projected = image_embedding
        
        # Normalize both to same scale
        text_norm = text_embedding / np.linalg.norm(text_embedding)
        image_norm = image_projected / np.linalg.norm(image_projected)
        
        # Fuse embeddings (both now 384 dimensions)
        fused_embedding = self.fuse_embeddings(text_norm, image_norm, fusion_weight)
        
        return {
            'caption': caption,
            'embedding': fused_embedding.tolist(),
            'image_type': image_type,
            'confidence': confidence,
            'fusion_weight': fusion_weight
        }

