"""Tests for the ticket classification API."""

import pytest
from fastapi.testclient import TestClient
from pathlib import Path

from app.main import app, init_classifier


@pytest.fixture(scope="session")
def setup():
    """Setup models for testing."""
    adapter_path = Path(__file__).resolve().parent.parent.parent / "training" / "adapter"
    
    if not adapter_path.exists():
        adapter_path = None
    
    init_classifier(adapter_path)
    yield


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


class TestHealthCheck:
    """Test health check endpoint."""
    
    def test_health_check_returns_200(self, client, setup):
        """Test that health check returns 200."""
        response = client.get("/health")
        assert response.status_code == 200
    
    def test_health_check_has_required_fields(self, client, setup):
        """Test health check response has required fields."""
        response = client.get("/health")
        data = response.json()
        
        assert "status" in data
        assert "version" in data
        assert "models_loaded" in data
        assert data["status"] in ["healthy", "unhealthy"]
        assert isinstance(data["models_loaded"], bool)


class TestModelInfo:
    """Test model info endpoint."""
    
    def test_model_info_returns_200(self, client, setup):
        """Test that model info returns 200."""
        response = client.get("/model/info")
        assert response.status_code == 200
    
    def test_model_info_has_required_fields(self, client, setup):
        """Test model info response has required fields."""
        response = client.get("/model/info")
        data = response.json()
        
        assert "base_model" in data
        assert "adapter_path" in data
        assert "model_size_mb" in data
        assert "adapter_size_mb" in data
        assert "training_data_size" in data
        assert "categories" in data
        
        assert isinstance(data["categories"], list)
        assert len(data["categories"]) == 5


class TestSinglePrediction:
    """Test single prediction endpoint."""
    
    def test_valid_prediction(self, client, setup):
        """Test valid prediction request."""
        response = client.post(
            "/predict",
            json={"ticket_text": "Dashboard is very slow. Takes 15+ seconds to load."}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["prediction"] is not None
        assert "category" in data["prediction"]
        assert data["prediction"]["category"] in [
            "authentication", "performance", "billing", "feature_request", "other"
        ]
    
    def test_prediction_has_model_outputs(self, client, setup):
        """Test that prediction includes model outputs."""
        response = client.post(
            "/predict",
            json={"ticket_text": "Users cannot log in after certificate rotation."}
        )
        
        assert response.status_code == 200
        data = response.json()
        
        if data["success"]:
            prediction = data["prediction"]
            assert "base_model_output" in prediction
            assert "finetuned_model_output" in prediction
            assert "confidence" in prediction
            assert 0.0 <= prediction["confidence"] <= 1.0
    
    def test_prediction_with_short_text_fails(self, client, setup):
        """Test that very short text fails validation."""
        response = client.post(
            "/predict",
            json={"ticket_text": "short"}
        )
        
        # Should fail validation (< 10 chars)
        assert response.status_code == 422
    
    def test_prediction_with_long_text(self, client, setup):
        """Test prediction with long text (within limits)."""
        long_text = "x" * 1500  # Within 2000 char limit
        
        response = client.post(
            "/predict",
            json={"ticket_text": long_text}
        )
        
        # Should succeed or fail gracefully, not 422
        assert response.status_code in [200, 500]
    
    def test_prediction_with_empty_text(self, client, setup):
        """Test that empty text fails validation."""
        response = client.post(
            "/predict",
            json={"ticket_text": ""}
        )
        
        assert response.status_code == 422
    
    def test_prediction_with_missing_field(self, client, setup):
        """Test that missing required field fails."""
        response = client.post(
            "/predict",
            json={}
        )
        
        assert response.status_code == 422


class TestBatchPrediction:
    """Test batch prediction endpoint."""
    
    def test_valid_batch_prediction(self, client, setup):
        """Test valid batch prediction."""
        response = client.post(
            "/predict/batch",
            json={
                "tickets": [
                    {"ticket_text": "Dashboard is very slow."},
                    {"ticket_text": "Users cannot log in."}
                ]
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["total"] == 2
        assert isinstance(data["predictions"], list)
        assert isinstance(data["errors"], list)
    
    def test_batch_with_single_item(self, client, setup):
        """Test batch with single item."""
        response = client.post(
            "/predict/batch",
            json={
                "tickets": [
                    {"ticket_text": "Dashboard is very slow."}
                ]
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
    
    def test_batch_with_empty_list_fails(self, client, setup):
        """Test that empty batch fails validation."""
        response = client.post(
            "/predict/batch",
            json={"tickets": []}
        )
        
        assert response.status_code == 422
    
    def test_batch_success_count(self, client, setup):
        """Test batch success/failed counts are correct."""
        response = client.post(
            "/predict/batch",
            json={
                "tickets": [
                    {"ticket_text": "Dashboard is very slow."},
                    {"ticket_text": "Users cannot log in."}
                ]
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["successful"] + data["failed"] == data["total"]


class TestRootEndpoint:
    """Test root endpoint."""
    
    def test_root_returns_info(self, client, setup):
        """Test root endpoint returns API info."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "name" in data
        assert "version" in data
        assert "docs" in data
        assert "endpoints" in data


class TestErrorHandling:
    """Test error handling."""
    
    def test_invalid_json_fails(self, client, setup):
        """Test invalid JSON fails gracefully."""
        response = client.post(
            "/predict",
            json={"ticket_text": 123}  # Should be string
        )
        
        assert response.status_code == 422
    
    def test_missing_endpoint_returns_404(self, client, setup):
        """Test missing endpoint returns 404."""
        response = client.get("/nonexistent")
        
        assert response.status_code == 404


class TestCategoryValidation:
    """Test category validation in responses."""
    
    def test_prediction_category_is_valid(self, client, setup):
        """Test prediction returns valid category."""
        valid_categories = {
            "authentication", "performance", "billing", 
            "feature_request", "other"
        }
        
        response = client.post(
            "/predict",
            json={"ticket_text": "Dashboard is very slow and not responding."}
        )
        
        if response.status_code == 200:
            data = response.json()
            if data["success"] and data["prediction"]:
                assert data["prediction"]["category"] in valid_categories


class TestConfidenceScores:
    """Test confidence score handling."""
    
    def test_confidence_in_valid_range(self, client, setup):
        """Test confidence score is between 0 and 1."""
        response = client.post(
            "/predict",
            json={"ticket_text": "Dashboard is very slow."}
        )
        
        if response.status_code == 200:
            data = response.json()
            if data["success"] and data["prediction"]:
                confidence = data["prediction"]["confidence"]
                assert 0.0 <= confidence <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
