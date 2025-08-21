from fastapi import APIRouter, UploadFile, File, HTTPException
import sys
import os

# Add the current directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# Direct imports from the files
from extraction_service import service
from extraction_schema import NumberPlateExtractionResponse
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Number Plate Extraction"])

@router.post("/extract-plate", response_model=NumberPlateExtractionResponse)
async def extract_number_plate(file: UploadFile = File(...)):
    """
    Extract number plate from uploaded image
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=400,
                detail="File must be an image"
            )
        
        # Read image bytes
        image_bytes = await file.read()
        
        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Empty file uploaded"
            )
        
        logger.info(f"Processing image: {file.filename}")
        
        # Extract number plate
        result = service.extract_number_plate(image_bytes)
        
        return NumberPlateExtractionResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing request: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

@router.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    return {"status": "healthy", "service": "Number Plate Extraction API"}