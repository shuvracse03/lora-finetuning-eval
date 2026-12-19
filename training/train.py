#!/usr/bin/env python3
"""
LoRA fine-tuning for support ticket classification.

Trains a LoRA adapter on top of Qwen/Qwen2.5-0.5B-Instruct and saves the
resulting adapter weights to training/adapter/. Intermediate Trainer
checkpoints are written to a temporary directory and discarded, so only the
final adapter and config are kept on disk.
"""

import json
import time
import random
import tempfile
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_dataset_from_jsonl(path: Path, name: str = "data"):
    """Load JSONL dataset into HuggingFace Dataset"""
    examples = []
    with open(path) as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    
    print(f"  ✓ Loaded {len(examples)} examples from {path.name}")
    return Dataset.from_dict({
        "text": [create_prompt(ex) for ex in examples],
    })

def create_prompt(example: dict) -> str:
    """Create training prompt from example"""
    prompt = f"""Ticket: {example['ticket_text']}

Classify: Category={example['category']}, Priority={example['priority']}, Team={example['team']}, Sentiment={example['sentiment']}"""
    
    return prompt

def get_model_and_tokenizer(model_name: str):
    """Load base model and tokenizer"""
    print(f"\n🔄 Loading model: {model_name}")
    print("-" * 70)
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map="cpu",
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  ✓ Model loaded: {total_params:,} parameters")
    print(f"  ✓ Tokenizer: vocab_size={len(tokenizer)}")
    
    return model, tokenizer

def setup_lora(model, lora_rank: int = 8, lora_alpha: int = 16):
    """Setup LoRA adapter"""
    print(f"\n🎯 Setting up LoRA")
    print("-" * 70)
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "v_proj"],
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100 * trainable / total
    
    print(f"  ✓ LoRA rank: {lora_rank}")
    print(f"  ✓ Trainable parameters: {trainable:,} ({pct:.2f}%)")
    
    return model

def tokenize_function(examples, tokenizer, max_length: int = 256):
    """Tokenize examples"""
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding="max_length",
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

def run_training():
    """Main training pipeline: load data, train LoRA adapter, save results."""
    
    set_seed(42)
    
    training_dir = Path(__file__).resolve().parent
    repo_root = training_dir.parent
    dataset_dir = repo_root / "data" / "processed"
    output_dir = training_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("  LoRA FINE-TUNING")
    print("="*70)
    
    config = {
        "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "learning_rate": 1e-4,
        "num_epochs": 3,
        "batch_size": 1,
        "max_seq_length": 256,
        "lora_rank": 8,
        "lora_alpha": 16,
        "seed": 42,
    }
    
    print(f"\n📋 Configuration")
    print("-" * 70)
    for key, value in config.items():
        print(f"  {key:<20} {value}")
    
    # Load data
    print(f"\n📂 Loading dataset")
    print("-" * 70)
    train_dataset = load_dataset_from_jsonl(dataset_dir / "train.jsonl")
    val_dataset = load_dataset_from_jsonl(dataset_dir / "val.jsonl")
    
    # Load model
    model, tokenizer = get_model_and_tokenizer(config["model_name"])
    
    # Setup LoRA
    model = setup_lora(model, config["lora_rank"], config["lora_alpha"])
    
    # Tokenize
    print(f"\n🔤 Tokenizing datasets")
    print("-" * 70)
    train_tokenized = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer, config["max_seq_length"]),
        batched=True,
        remove_columns=["text"],
    )
    val_tokenized = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer, config["max_seq_length"]),
        batched=True,
        remove_columns=["text"],
    )
    
    print(f"  ✓ Train: {len(train_tokenized)} examples")
    print(f"  ✓ Val: {len(val_tokenized)} examples")
    
    # Training
    print(f"\n🚀 Starting training")
    print("-" * 70)
    
    # Trainer checkpoints are written to a temp dir and discarded; only the
    # final adapter (saved below) is kept under version control.
    with tempfile.TemporaryDirectory(prefix="lora_ckpt_") as tmp_ckpt_dir:
        training_args = TrainingArguments(
            output_dir=tmp_ckpt_dir,
            num_train_epochs=config["num_epochs"],
            per_device_train_batch_size=config["batch_size"],
            per_device_eval_batch_size=config["batch_size"],
            learning_rate=config["learning_rate"],
            weight_decay=0.01,
            logging_steps=1,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            seed=config["seed"],
            fp16=False,
            dataloader_num_workers=0,
        )
        
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        )
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_tokenized,
            eval_dataset=val_tokenized,
            data_collator=data_collator,
        )
        
        start_time = time.time()
        train_result = trainer.train()
        duration = time.time() - start_time
        
        print(f"\n✅ Training complete!")
        print(f"  Duration: {duration/60:.1f} minutes")
        print(f"  Final loss: {train_result.training_loss:.4f}")
        
        # Evaluate
        print(f"\n📊 Validation")
        print("-" * 70)
        eval_results = trainer.evaluate(val_tokenized)
        print(f"  Eval loss: {eval_results['eval_loss']:.4f}")
    
    # Save adapter (only the final, best-checkpoint weights persist)
    print(f"\n💾 Saving adapter")
    print("-" * 70)
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    
    adapter_size = sum(
        f.stat().st_size for f in adapter_dir.rglob("*") if f.is_file()
    ) / (1024 * 1024)
    print(f"  ✓ Saved to: {adapter_dir}")
    print(f"  ✓ Size: {adapter_size:.2f} MB")
    
    # Save config
    config_path = output_dir / "config.json"
    config["adapter_path"] = "training/adapter"
    config["training_time_seconds"] = duration
    config["training_time_minutes"] = duration / 60
    config["final_loss"] = float(train_result.training_loss)
    config["eval_loss"] = float(eval_results["eval_loss"])
    config_path.write_text(json.dumps(config, indent=2))
    
    # Summary
    print(f"\n" + "="*70)
    print("  ✅ TRAINING COMPLETE")
    print("="*70)
    print(f"\n  Exit Criteria:")
    print(f"  ✓ Training completed successfully")
    print(f"  ✓ Adapter saved ({adapter_size:.2f} MB)")
    print(f"  ✓ Config saved")
    print(f"  ✓ Results: {output_dir}")
    print(f"\n  Metrics:")
    print(f"  - Training loss: {train_result.training_loss:.4f}")
    print(f"  - Validation loss: {eval_results['eval_loss']:.4f}")
    print(f"  - Duration: {duration/60:.1f} minutes")
    print(f"  - Epochs: {config['num_epochs']}")
    print(f"\n  Next: run evaluation/evaluate.py to compare base vs. fine-tuned\n")

if __name__ == "__main__":
    run_training()
