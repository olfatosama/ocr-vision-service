"""
Image classification using CLIP zero-shot classification.
"""

import torch


class ImageClassifier:
    """Classifies images into types using CLIP zero-shot classification."""
    
    IMAGE_TYPES = {
        'photo': 0.6,      # Natural photos - lower text weight
        'chart': 0.8,      # Charts/graphs - high text weight
        'diagram': 0.7,    # Technical diagrams - balanced
        'screenshot': 0.8, # Screenshots - high text weight
        'table': 0.9,      # Tables - very high text weight
        'document': 0.9,   # Scanned documents - very high text weight
        'drawing': 0.5,    # Artistic drawings - lower text weight
        'logo': 0.4        # Logos/icons - lower text weight
    }
    
    def __init__(self, model, processor):
        """
        Initialize image classifier.
        
        Args:
            model: CLIP model instance
            processor: CLIP processor instance
        """
        self.model = model
        self.processor = processor
        
        # Define classification prompts
        self.prompts = [
            "a photo of a natural scene or person",
            "a chart or graph with data visualization",
            "a technical diagram or flowchart",
            "a screenshot of a computer interface",
            "a table with rows and columns",
            "a scanned document with text",
            "a drawing or artistic illustration",
            "a logo or icon"
        ]
    
    def classify(self, image):
        """
        Classify image type using CLIP.
        
        Args:
            image: PIL Image
            
        Returns:
            tuple: (image_type, confidence, fusion_weight)
        """
        inputs = self.processor(
            text=self.prompts,
            images=image,
            return_tensors="pt",
            padding=True
        )
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)
        
        # Get top prediction
        top_prob, top_idx = probs[0].max(0)
        image_types = list(self.IMAGE_TYPES.keys())
        predicted_type = image_types[top_idx.item()]
        confidence = top_prob.item()
        fusion_weight = self.IMAGE_TYPES[predicted_type]
        
        return predicted_type, confidence, fusion_weight

