from pydantic import BaseModel, Field
from typing import Optional

class NumberPlateExtractionResponse(BaseModel):
    """Response model for number plate extraction"""
    number_plate: Optional[str] = Field(None, description="The extracted number plate")
    confidence: Optional[float] = Field(None, description="Detection confidence score")
    success: bool = Field(True, description="Whether the extraction was successful")
    message: Optional[str] = Field(None, description="Status message")

