"""
Configuration settings for the Number Plate Extraction API
"""
import os
from pydantic import BaseModel

class Settings(BaseModel):
    """Application settings"""
    
    # API Settings
    api_title: str = "Number Plate Extraction API"
    api_description: str = "API for extracting number plates from vehicle images using YOLO and OCR"
    api_version: str = "1.0.0"
    
    # Model Settings
    yolo_model_path: str = os.path.join("app", "services", "Yolo_model_weights", "best.pt")
    ocr_model_id: str = "microsoft/trocr-small-printed"
    confidence_threshold: float = 0.3
    
    # Server Settings
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Global settings instance
settings = Settings()
