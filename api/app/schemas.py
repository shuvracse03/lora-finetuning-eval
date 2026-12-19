"""Request and response schemas for the API."""

from pydantic import BaseModel, ConfigDict, Field
from typing import List, Optional, Literal


class PredictRequest(BaseModel):
    """Request schema for single ticket prediction."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "ticket_text": "Users cannot log in after the SSL certificate was rotated yesterday."
            }
        }
    )

    ticket_text: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Support ticket text to classify"
    )


class PredictionResult(BaseModel):
    """Prediction result for a single ticket."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "category": "authentication",
                "base_model_output": "Authentication issue with certificate rotation",
                "finetuned_model_output": "Authentication issue with certificate rotation",
                "confidence": 1.0
            }
        }
    )

    category: Literal[
        "authentication",
        "performance",
        "billing",
        "feature_request",
        "other"
    ] = Field(..., description="Classified ticket category")

    base_model_output: str = Field(..., description="Raw output from base model")
    finetuned_model_output: Optional[str] = Field(
        None,
        description="Raw output from fine-tuned model (if available)"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score (0-1)"
    )


class PredictResponse(BaseModel):
    """Response schema for prediction endpoint."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "success": True,
                "prediction": {
                    "category": "authentication",
                    "base_model_output": "Authentication issue with certificate rotation",
                    "finetuned_model_output": "Authentication issue with certificate rotation",
                    "confidence": 1.0
                },
                "error": None
            }
        }
    )

    success: bool = Field(..., description="Whether prediction succeeded")
    prediction: Optional[PredictionResult] = Field(None, description="Prediction result")
    error: Optional[str] = Field(None, description="Error message if prediction failed")


class BatchPredictRequest(BaseModel):
    """Request schema for batch predictions."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "tickets": [
                    {"ticket_text": "Dashboard is very slow."},
                    {"ticket_text": "Need dark mode feature."}
                ]
            }
        }
    )

    tickets: List[PredictRequest] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of tickets to classify"
    )


class BatchPredictResponse(BaseModel):
    """Response schema for batch predictions."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "success": True,
                "predictions": [
                    {
                        "category": "performance",
                        "base_model_output": "Performance issue",
                        "finetuned_model_output": "Performance issue",
                        "confidence": 1.0
                    }
                ],
                "errors": [],
                "total": 1,
                "successful": 1,
                "failed": 0
            }
        }
    )

    success: bool = Field(..., description="Whether batch processing succeeded")
    predictions: List[PredictionResult] = Field(
        default_factory=list,
        description="List of predictions"
    )
    errors: List[str] = Field(
        default_factory=list,
        description="List of errors (one per input)"
    )
    total: int = Field(..., description="Total tickets processed")
    successful: int = Field(..., description="Successful predictions")
    failed: int = Field(..., description="Failed predictions")


class HealthResponse(BaseModel):
    """Health check response."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "healthy",
                "version": "1.0.0",
                "models_loaded": True
            }
        }
    )

    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    models_loaded: bool = Field(..., description="Whether models are loaded")


class ModelInfoResponse(BaseModel):
    """Model information response."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
                "adapter_path": "training/adapter",
                "model_size_mb": 2780,
                "adapter_size_mb": 2.07,
                "training_data_size": 21,
                "categories": ["authentication", "performance", "billing", "feature_request", "other"]
            }
        }
    )

    base_model: str = Field(..., description="Base model identifier")
    adapter_path: str = Field(..., description="Path to LoRA adapter")
    model_size_mb: float = Field(..., description="Model size in MB")
    adapter_size_mb: float = Field(..., description="Adapter size in MB")
    training_data_size: int = Field(..., description="Number of training examples")
    categories: List[str] = Field(..., description="Supported categories")
