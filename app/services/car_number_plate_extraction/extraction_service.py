from PIL import Image
import cv2
import re
from ultralytics import YOLO
import os
import numpy as np
from transformers import VisionEncoderDecoderModel, TrOCRProcessor, AutoTokenizer
import torch
import torchvision.transforms as transforms
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NumberPlateExtractionService:
    def __init__(self):
        # Load YOLOv10 model
        model_path = os.path.join(os.path.dirname(__file__), '..', 'Yolo_model_weights', 'best.pt')
        try:
            self.yolo_model = YOLO(model_path)
            logger.info("YOLO model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            self.yolo_model = None

        # Load the Hugging Face TrOCR model
        model_id = "microsoft/trocr-small-printed"
        try:
            self.processor = TrOCRProcessor.from_pretrained(model_id)
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model_hf = VisionEncoderDecoderModel.from_pretrained(model_id)
            logger.info(f"Successfully loaded Hugging Face TrOCR model from {model_id}")
        except Exception as e:
            logger.error(f"Failed to load Hugging Face model {model_id}. Error: {e}")
            self.processor = None
            self.tokenizer = None
            self.model_hf = None

        # Define image transformations
        self.transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def extract_number_plate(self, image_bytes: bytes) -> dict:
        """
        Extract number plate from image bytes
        """
        try:
            # Convert bytes to opencv image
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                return {
                    "number_plate": None,
                    "confidence": 0.0,
                    "success": False,
                    "message": "Invalid image format"
                }

            # Check if YOLO model is loaded
            if self.yolo_model is None:
                return {
                    "number_plate": None,
                    "confidence": 0.0,
                    "success": False,
                    "message": "YOLO model not loaded"
                }

            # Perform inference with YOLO
            results = self.yolo_model(img)

            logger.info("Processing YOLO detections...")
            
            # Process detections
            best_detection = None
            best_confidence = 0.0
            
            for i, det in enumerate(results[0].boxes.data):
                x1, y1, x2, y2, conf, cls = det
                logger.info(f"Detection {i+1}: Confidence: {conf:.2f}, Class: {int(cls)}")

                if conf > 0.38:  # Keep the best detection
                    best_detection = {
                        'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'confidence': float(conf)
                    }
                    best_confidence = float(conf)

            if best_detection is None:
                return {
                    "number_plate": None,
                    "confidence": 0.0,
                    "success": False,
                    "message": "No number plate detected"
                }

            # Extract the best detection
            x1, y1, x2, y2 = best_detection['bbox']
            confidence = best_detection['confidence']
            
            # Crop the image to get the number plate region
            cropped_plate_cv2 = img[y1:y2, x1:x2]

            if cropped_plate_cv2.size == 0:
                return {
                    "number_plate": None,
                    "confidence": confidence,
                    "success": False,
                    "message": "Invalid crop region"
                }

            # Extract text using Hugging Face OCR
            extracted_text = self._extract_text_with_hf_ocr(cropped_plate_cv2)
            
            if extracted_text:
                # Clean the extracted text
                cleaned_text = self._clean_text(extracted_text)
                return {
                    "number_plate": cleaned_text,
                    "confidence": confidence,
                    "success": True,
                    "message": "Number plate extracted successfully"
                }
            else:
                return {
                    "number_plate": None,
                    "confidence": confidence,
                    "success": False,
                    "message": "Failed to extract text from detected region"
                }

        except Exception as e:
            logger.error(f"Error during number plate extraction: {e}")
            return {
                "number_plate": None,
                "confidence": 0.0,
                "success": False,
                "message": f"Extraction failed: {str(e)}"
            }

    def _extract_text_with_hf_ocr(self, cropped_image):
        """Extract text using Hugging Face TrOCR model"""
        if self.model_hf is None or self.processor is None or self.tokenizer is None:
            logger.warning("Hugging Face TrOCR model, processor, or tokenizer not loaded")
            return None

        try:
            # Convert the cropped OpenCV image (BGR) to a Pillow Image (RGB)
            cropped_plate_pil = Image.fromarray(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))

            # Use the TrOCR processor to prepare inputs
            inputs = self.processor(images=cropped_plate_pil, return_tensors="pt")

            # Perform inference with the Hugging Face model
            generated_ids = self.model_hf.generate(**inputs)

            # Decode the generated IDs to text using the tokenizer
            extracted_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)

            logger.info(f"Extracted text: {extracted_text}")
            return extracted_text

        except Exception as e:
            logger.error(f"Error during Hugging Face OCR processing: {e}")
            return None

    def _clean_text(self, text: str) -> str:
        """Clean extracted text to remove unwanted characters"""
        if not text:
            return ""
        
        # Remove extra whitespace and convert to uppercase
        cleaned = text.strip().upper()
        
        # Keep only alphanumeric characters and spaces
        cleaned = re.sub(r'[^A-Z0-9\s]', '', cleaned)
        
        # Remove extra spaces
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        return cleaned

# Global service instance
service = NumberPlateExtractionService()