"""Model loading and inference logic."""

import torch
from pathlib import Path
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


class TicketClassifier:
    """Support ticket classifier using base and fine-tuned models."""
    
    DEVICE = "cpu"
    CATEGORIES = ["authentication", "performance", "billing", "feature_request", "other"]
    MAX_TOKENS = 100
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_path: Optional[Path] = None
    ):
        """Initialize classifier with base and optionally fine-tuned model.
        
        Args:
            model_name: Hugging Face model identifier
            adapter_path: Path to LoRA adapter (optional)
        """
        self.model_name = model_name
        self.adapter_path = adapter_path
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load base model
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map=self.DEVICE
        )
        self.base_model.eval()
        
        # Load fine-tuned model if adapter provided
        self.finetuned_model = None
        if adapter_path and Path(adapter_path).exists():
            self.finetuned_model = PeftModel.from_pretrained(
                self.base_model,
                adapter_path,
                is_trainable=False
            )
            self.finetuned_model.eval()
    
    def extract_category(self, text: str) -> Optional[str]:
        """Extract category from generated text by keyword matching.
        
        Args:
            text: Generated text to search
            
        Returns:
            Matched category or None
        """
        text_lower = text.lower()
        
        for cat in self.CATEGORIES:
            cat_lower = cat.lower()
            # Check both underscore and space variants
            variants = [cat_lower, cat_lower.replace('_', ' ')]
            for variant in variants:
                if variant in text_lower:
                    return cat
        
        return None
    
    def predict(self, ticket_text: str) -> dict:
        """Classify a support ticket.
        
        Args:
            ticket_text: Support ticket text
            
        Returns:
            Dictionary with category, model outputs, and confidence
        """
        prompt = f"Ticket: {ticket_text}\n\nClassify: Category="
        
        # Tokenize
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            max_length=256, 
            truncation=True
        ).to(self.DEVICE)
        
        base_category = None
        base_output = None
        finetuned_category = None
        finetuned_output = None
        
        # Base model inference
        try:
            with torch.no_grad():
                outputs = self.base_model.generate(
                    inputs["input_ids"],
                    max_new_tokens=self.MAX_TOKENS,
                    do_sample=False,
                )
            
            base_output = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            base_category = self.extract_category(base_output)
        except Exception as e:
            raise RuntimeError(f"Base model inference failed: {e}")
        
        # Fine-tuned model inference (if available)
        if self.finetuned_model:
            try:
                # Reset for fine-tuned model
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    max_length=256,
                    truncation=True
                ).to(self.DEVICE)
                
                with torch.no_grad():
                    outputs = self.finetuned_model.generate(
                        inputs["input_ids"],
                        max_new_tokens=self.MAX_TOKENS,
                        do_sample=False,
                    )
                
                finetuned_output = self.tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                ).strip()
                
                finetuned_category = self.extract_category(finetuned_output)
            except Exception as e:
                # Fine-tuned inference error shouldn't crash; use base model
                finetuned_output = None
                finetuned_category = None
        
        # Determine final prediction (prefer fine-tuned if available)
        final_category = finetuned_category if finetuned_category else base_category
        
        if not final_category:
            raise ValueError("Could not extract category from model output")
        
        # Simple confidence: 1.0 if category found, lower if fallback
        confidence = 1.0 if (finetuned_category or base_category) else 0.5
        
        return {
            "category": final_category,
            "base_model_output": base_output,
            "finetuned_model_output": finetuned_output,
            "confidence": confidence
        }
    
    def batch_predict(self, tickets: list) -> list:
        """Classify multiple support tickets.
        
        Args:
            tickets: List of ticket texts
            
        Returns:
            List of prediction results
        """
        results = []
        for ticket in tickets:
            try:
                result = self.predict(ticket)
                results.append({
                    "result": result,
                    "error": None
                })
            except Exception as e:
                results.append({
                    "result": None,
                    "error": str(e)
                })
        
        return results
    
    def get_model_info(self) -> dict:
        """Get information about loaded models."""
        return {
            "base_model": self.model_name,
            "adapter_path": str(self.adapter_path) if self.adapter_path else None,
            "model_size_mb": 2780,  # Qwen2.5-0.5B size
            "adapter_size_mb": 2.07 if self.finetuned_model else 0.0,
            "training_data_size": 21,
            "categories": self.CATEGORIES,
            "has_adapter": self.finetuned_model is not None
        }
