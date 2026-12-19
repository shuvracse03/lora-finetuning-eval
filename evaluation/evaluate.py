"""
Evaluation & Analysis

Compares base vs. fine-tuned model performance on the locked test set.
Both models generate free-form text (not JSON), so predicted categories are
extracted from the generated text via keyword matching.
"""

import json
import sys
from pathlib import Path
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# Configuration
DEVICE = "cpu"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_SET_PATH = REPO_ROOT / "data" / "processed" / "test.jsonl"
ADAPTER_PATH = REPO_ROOT / "training" / "adapter"
METADATA_PATH = REPO_ROOT / "data" / "processed" / "metadata.json"
OUTPUT_DIR = Path(__file__).parent / "results"

OUTPUT_DIR.mkdir(exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


def load_test_set():
    """Load locked test set."""
    examples = []
    with open(TEST_SET_PATH) as f:
        for line in f:
            examples.append(json.loads(line))
    return examples


def load_metadata():
    """Load dataset metadata."""
    with open(METADATA_PATH) as f:
        return json.load(f)


def extract_category_from_text(text: str, valid_categories: list) -> str:
    """Extract category from generated text by checking for mentions.
    
    Handles both underscore (feature_request) and space (Feature Request) variants.
    """
    text_lower = text.lower()
    
    # Check which categories are mentioned in the text
    found_categories = []
    for cat in valid_categories:
        cat_lower = cat.lower()
        # Check both underscore and space variants
        variants = [cat_lower, cat_lower.replace('_', ' ')]
        for variant in variants:
            if variant in text_lower:
                found_categories.append(cat)
                break
    
    # Return the first found category, or None if none found
    if found_categories:
        return found_categories[0]
    
    return None


def run_inference(model, tokenizer, examples, model_name="base", valid_categories=None):
    """Run inference on test set."""
    if valid_categories is None:
        valid_categories = []
    
    predictions = []
    
    for idx, example in enumerate(examples):
        try:
            # Create prompt using the same format as training
            ticket_text = example.get('ticket_text', '')
            prompt = f"Ticket: {ticket_text}\n\nClassify: Category="
            
            # Tokenize
            inputs = tokenizer(prompt, return_tensors="pt", max_length=256, truncation=True).to(DEVICE)
            
            # Generate (output only assistant tokens)
            with torch.no_grad():
                outputs = model.generate(
                    inputs["input_ids"],
                    max_new_tokens=100,
                    do_sample=False,
                )
            
            # Decode
            generated_text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            generated_text = generated_text.strip()
            
            # Try to extract category from generated text
            predicted_category = extract_category_from_text(generated_text, valid_categories)
            
            predictions.append({
                "example_id": idx,
                "ticket": ticket_text[:100],
                "true_category": example.get("category"),
                "generated_text": generated_text[:200],
                "predicted_category": predicted_category,
                "valid_prediction": predicted_category is not None,
            })
            
            status = "✓" if predicted_category else "?"
            print(f"[{model_name}] {idx+1}/{len(examples)}: {status} Pred={predicted_category}, True={example.get('category')}")
            
        except Exception as e:
            print(f"[{model_name}] {idx+1}/{len(examples)}: ERROR - {str(e)[:50]}")
            predictions.append({
                "example_id": idx,
                "ticket": example.get("ticket_text", "")[:100],
                "true_category": example.get("category"),
                "generated_text": f"ERROR: {str(e)[:100]}",
                "predicted_category": None,
                "valid_prediction": False,
            })
    
    return predictions


def compute_metrics(predictions, metadata):
    """Compute evaluation metrics."""
    # Extract valid predictions
    valid_preds = [p for p in predictions if p["valid_prediction"]]
    
    if not valid_preds:
        return {"error": "No valid predictions"}
    
    true_categories = [p["true_category"] for p in valid_preds]
    pred_categories = [p["predicted_category"] for p in valid_preds]
    
    # Compute metrics
    categories = list(metadata["distributions"]["category"].keys())
    
    return {
        "valid_count": len(valid_preds),
        "total_count": len(predictions),
        "accuracy": accuracy_score(true_categories, pred_categories),
        "macro_f1": f1_score(true_categories, pred_categories, average="macro", zero_division=0),
        "weighted_f1": f1_score(true_categories, pred_categories, average="weighted", zero_division=0),
        "classification_report": classification_report(
            true_categories, pred_categories, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(true_categories, pred_categories, labels=categories).tolist(),
        "categories": categories,
    }


def analyze_improvements_regressions(base_preds, finetuned_preds):
    """Analyze where fine-tuned improved vs regressed."""
    improved = []
    regressed = []
    
    for bp, fp in zip(base_preds, finetuned_preds):
        base_correct = bp["valid_prediction"] and bp["predicted_category"] == bp["true_category"]
        ft_correct = fp["valid_prediction"] and fp["predicted_category"] == fp["true_category"]
        
        if not base_correct and ft_correct:
            improved.append({
                "example_id": bp["example_id"],
                "ticket": bp["ticket"],
                "true_category": bp["true_category"],
                "base_pred": bp["predicted_category"],
                "ft_pred": fp["predicted_category"],
                "base_text": bp["generated_text"][:100],
                "ft_text": fp["generated_text"][:100],
            })
        elif base_correct and not ft_correct:
            regressed.append({
                "example_id": bp["example_id"],
                "ticket": bp["ticket"],
                "true_category": bp["true_category"],
                "base_pred": bp["predicted_category"],
                "ft_pred": fp["predicted_category"],
                "base_text": bp["generated_text"][:100],
                "ft_text": fp["generated_text"][:100],
            })
    
    return improved, regressed


def main():
    print("=" * 70)
    print("Evaluation & Analysis: Base vs. Fine-Tuned Model")
    print("=" * 70)
    print()
    
    # Load data
    print("Loading test set and metadata...")
    test_examples = load_test_set()
    metadata = load_metadata()
    categories = list(metadata["distributions"]["category"].keys())
    print(f"✓ Loaded {len(test_examples)} test examples")
    print(f"✓ Categories: {categories}")
    print()
    
    # Load models
    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map=DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"✓ Loaded {MODEL_NAME}")
    print()
    
    # Evaluate base model
    print("=" * 70)
    print("EVALUATING BASE MODEL")
    print("=" * 70)
    base_predictions = run_inference(base_model, tokenizer, test_examples, "base", categories)
    base_metrics = compute_metrics(base_predictions, metadata)
    print()
    
    # Load and evaluate fine-tuned model
    print("Loading fine-tuned model (base + adapter)...")
    finetuned_model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH), device_map=DEVICE)
    print(f"✓ Loaded adapter from {ADAPTER_PATH}")
    print()
    
    print("=" * 70)
    print("EVALUATING FINE-TUNED MODEL")
    print("=" * 70)
    finetuned_predictions = run_inference(finetuned_model, tokenizer, test_examples, "finetuned", categories)
    finetuned_metrics = compute_metrics(finetuned_predictions, metadata)
    print()
    
    # Print results
    print("=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70)
    print()
    
    print("BASE MODEL:")
    if "error" not in base_metrics:
        print(f"  Accuracy: {base_metrics.get('accuracy', 'N/A'):.3f}")
        print(f"  Macro F1: {base_metrics.get('macro_f1', 'N/A'):.3f}")
        print(f"  Valid Predictions: {base_metrics.get('valid_count', 0)}/{base_metrics.get('total_count', 0)}")
    else:
        print(f"  ERROR: {base_metrics['error']}")
    print()
    
    print("FINE-TUNED MODEL:")
    if "error" not in finetuned_metrics:
        print(f"  Accuracy: {finetuned_metrics.get('accuracy', 'N/A'):.3f}")
        print(f"  Macro F1: {finetuned_metrics.get('macro_f1', 'N/A'):.3f}")
        print(f"  Valid Predictions: {finetuned_metrics.get('valid_count', 0)}/{finetuned_metrics.get('total_count', 0)}")
    else:
        print(f"  ERROR: {finetuned_metrics['error']}")
    print()
    
    # Compute delta
    if "accuracy" in base_metrics and "accuracy" in finetuned_metrics:
        acc_delta = finetuned_metrics["accuracy"] - base_metrics["accuracy"]
        f1_delta = finetuned_metrics["macro_f1"] - base_metrics["macro_f1"]
        
        print("DELTA (Fine-tuned minus Base):")
        emoji_acc = '📈' if acc_delta > 0 else '📉' if acc_delta < 0 else '➡️'
        emoji_f1 = '📈' if f1_delta > 0 else '📉' if f1_delta < 0 else '➡️'
        print(f"  Accuracy: {acc_delta:+.3f} {emoji_acc}")
        print(f"  Macro F1: {f1_delta:+.3f} {emoji_f1}")
    print()
    
    # Analyze improvements
    improved, regressed = analyze_improvements_regressions(base_predictions, finetuned_predictions)
    print("IMPROVEMENTS & REGRESSIONS:")
    print(f"  Improved: {len(improved)} examples")
    print(f"  Regressed: {len(regressed)} examples")
    if improved:
        for ex in improved[:2]:
            print(f"    ✓ Ex {ex['example_id']}: {ex['true_category']} (base: {ex['base_pred']} → ft: {ex['ft_pred']})")
    if regressed:
        for ex in regressed[:2]:
            print(f"    ✗ Ex {ex['example_id']}: {ex['true_category']} (base: {ex['base_pred']} → ft: {ex['ft_pred']})")
    print()
    
    # Save results
    print(f"Saving results to {OUTPUT_DIR}...")
    
    results = {
        "timestamp": TIMESTAMP,
        "test_set_size": len(test_examples),
        "note": "Models output text classifications, not JSON. Categories extracted by text matching.",
        "base_model": {
            "predictions": base_predictions,
            "metrics": {k: v for k, v in base_metrics.items() if k not in ["classification_report", "confusion_matrix"]},
        },
        "finetuned_model": {
            "predictions": finetuned_predictions,
            "metrics": {k: v for k, v in finetuned_metrics.items() if k not in ["classification_report", "confusion_matrix"]},
        },
        "comparison": {
            "improved": improved,
            "regressed": regressed,
            "accuracy_delta": finetuned_metrics.get("accuracy", 0) - base_metrics.get("accuracy", 0) if "accuracy" in base_metrics and "accuracy" in finetuned_metrics else None,
            "f1_delta": finetuned_metrics.get("macro_f1", 0) - base_metrics.get("macro_f1", 0) if "macro_f1" in base_metrics and "macro_f1" in finetuned_metrics else None,
        }
    }
    
    output_path = OUTPUT_DIR / "evaluation_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Saved to {output_path.relative_to(REPO_ROOT)}")
    print()
    print("=" * 70)
    print("✅ Evaluation complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
