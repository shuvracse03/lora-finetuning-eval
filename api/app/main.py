"""FastAPI application for ticket classification inference."""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import logging

from .schemas import (
    PredictRequest, PredictResponse, PredictionResult,
    BatchPredictRequest, BatchPredictResponse,
    HealthResponse, ModelInfoResponse
)
from .inference import TicketClassifier

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default adapter location: <repo_root>/training/adapter
DEFAULT_ADAPTER_PATH = Path(__file__).resolve().parent.parent.parent / "training" / "adapter"

# Global classifier instance
classifier = None


def init_classifier(adapter_path: Path = None):
    """Initialize the ticket classifier.
    
    Args:
        adapter_path: Path to LoRA adapter (optional)
    """
    global classifier
    
    try:
        logger.info("Loading models...")
        classifier = TicketClassifier(
            model_name="Qwen/Qwen2.5-0.5B-Instruct",
            adapter_path=adapter_path
        )
        logger.info("✓ Models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once on startup; nothing to tear down on shutdown."""
    adapter_path = DEFAULT_ADAPTER_PATH if DEFAULT_ADAPTER_PATH.exists() else None
    
    if adapter_path is None:
        logger.warning("Adapter not found, using base model only")
    
    init_classifier(adapter_path)
    yield


# Create FastAPI app
app = FastAPI(
    title="Ticket Classification API",
    description="Fine-tuned LLM for support ticket classification",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint.
    
    Returns:
        Health status and model loading state
    """
    return HealthResponse(
        status="healthy" if classifier else "unhealthy",
        version="1.0.0",
        models_loaded=classifier is not None
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    """Get model information.
    
    Returns:
        Model details and configuration
    """
    if not classifier:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    info = classifier.get_model_info()
    return ModelInfoResponse(
        base_model=info["base_model"],
        adapter_path=info["adapter_path"] or "none",
        model_size_mb=info["model_size_mb"],
        adapter_size_mb=info["adapter_size_mb"],
        training_data_size=info["training_data_size"],
        categories=info["categories"]
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Classify a single support ticket.
    
    Args:
        request: Ticket prediction request
        
    Returns:
        Classification result with model outputs
    """
    if not classifier:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        result = classifier.predict(request.ticket_text)
        
        return PredictResponse(
            success=True,
            prediction=PredictionResult(
                category=result["category"],
                base_model_output=result["base_model_output"],
                finetuned_model_output=result["finetuned_model_output"],
                confidence=result["confidence"]
            ),
            error=None
        )
    
    except ValueError as e:
        return PredictResponse(
            success=False,
            prediction=None,
            error=f"Classification failed: {str(e)}"
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(request: BatchPredictRequest):
    """Classify multiple support tickets in batch.
    
    Args:
        request: Batch prediction request
        
    Returns:
        List of classification results
    """
    if not classifier:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    predictions = []
    errors = []
    
    for ticket_request in request.tickets:
        try:
            result = classifier.predict(ticket_request.ticket_text)
            predictions.append(
                PredictionResult(
                    category=result["category"],
                    base_model_output=result["base_model_output"],
                    finetuned_model_output=result["finetuned_model_output"],
                    confidence=result["confidence"]
                )
            )
            errors.append(None)
        
        except Exception as e:
            predictions.append(None)
            errors.append(str(e))
            logger.warning(f"Batch prediction error: {e}")
    
    # Filter out None predictions
    successful_predictions = [p for p in predictions if p is not None]
    prediction_errors = [e for e in errors if e is not None]
    
    return BatchPredictResponse(
        success=len(prediction_errors) == 0,
        predictions=successful_predictions,
        errors=prediction_errors,
        total=len(request.tickets),
        successful=len(successful_predictions),
        failed=len(prediction_errors)
    )


@app.get("/")
async def root():
    """Root endpoint with API documentation."""
    return {
        "name": "Ticket Classification API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model/info",
        "endpoints": {
            "POST /predict": "Classify single ticket",
            "POST /predict/batch": "Classify multiple tickets",
            "GET /health": "Health check",
            "GET /model/info": "Model information"
        }
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
