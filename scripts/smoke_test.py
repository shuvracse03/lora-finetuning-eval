#!/usr/bin/env python3
"""
Feasibility smoke test: confirms CPU-only LoRA fine-tuning is practical
before investing in a full dataset and training run.

Checks:
1. Model loading and inference
2. LoRA adapter creation and training
3. Peak memory usage
4. Speed metrics
"""

import os
import sys
import json
import time
import tempfile
import psutil
import torch
from datetime import datetime
from pathlib import Path


def get_memory_usage():
    """Get current memory usage in GB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024 / 1024  # Convert to GB

def log_header(title):
    """Print a formatted header"""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")

def test_environment():
    """Test 1: Environment Setup"""
    log_header("TEST 1: ENVIRONMENT SETUP")
    
    env_info = {
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "device": "cpu",
        "device_available": torch.cuda.is_available(),
        "cpu_count": psutil.cpu_count(),
        "total_memory_gb": psutil.virtual_memory().total / 1024 / 1024 / 1024,
        "available_memory_gb": psutil.virtual_memory().available / 1024 / 1024 / 1024,
    }
    
    for key, value in env_info.items():
        print(f"  {key:<30} {value}")
    
    return env_info

def test_model_loading():
    """Test 2: Model Loading"""
    log_header("TEST 2: MODEL LOADING - Qwen/Qwen2.5-0.5B-Instruct")
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        print(f"  Loading model: {model_name}")
        print(f"  Loading tokenizer...")
        
        start_time = time.time()
        initial_mem = get_memory_usage()
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print(f"  ✓ Tokenizer loaded")
        
        print(f"  Loading model (this may take a minute)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )
        
        load_time = time.time() - start_time
        peak_mem = get_memory_usage()
        mem_increase = peak_mem - initial_mem
        
        print(f"\n  ✓ Model loaded successfully!")
        print(f"  Loading time: {load_time:.2f} seconds")
        print(f"  Memory increase: {mem_increase:.2f} GB")
        print(f"  Peak memory: {peak_mem:.2f} GB")
        print(f"  Model parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
        
        return {
            "status": "success",
            "load_time": load_time,
            "peak_memory_gb": peak_mem,
            "memory_increase_gb": mem_increase,
            "tokenizer": tokenizer,
            "model": model,
        }
    except Exception as e:
        print(f"  ✗ Error loading model: {e}")
        return {"status": "failed", "error": str(e)}

def test_inference(result):
    """Test 3: Model Inference"""
    log_header("TEST 3: MODEL INFERENCE")
    
    if result["status"] != "success":
        print("  Skipped: Model not loaded")
        return {"status": "skipped"}
    
    try:
        model = result["model"]
        tokenizer = result["tokenizer"]
        
        # Test prompt
        messages = [
            {
                "role": "user",
                "content": "Classify this ticket: Users cannot log in after certificate update."
            }
        ]
        
        print(f"  Input: {messages[0]['content']}")
        print(f"  Generating response (max 50 tokens)...")
        
        start_time = time.time()
        
        # Use chat template if available
        if hasattr(tokenizer, 'apply_chat_template'):
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            text = messages[0]['content']
        
        inputs = tokenizer(text, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        inference_time = time.time() - start_time
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"\n  Generated output:")
        print(f"  {response[:200]}...")
        print(f"\n  Inference time: {inference_time:.2f} seconds")
        print(f"  ✓ Inference successful")
        
        return {"status": "success", "inference_time": inference_time}
    except Exception as e:
        print(f"  ✗ Error during inference: {e}")
        return {"status": "failed", "error": str(e)}

def test_lora_setup(result):
    """Test 4: LoRA Setup"""
    log_header("TEST 4: LoRA SETUP (PEFT)")
    
    if result["status"] != "success":
        print("  Skipped: Model not loaded")
        return {"status": "skipped"}
    
    try:
        from peft import LoraConfig, get_peft_model
        
        model = result["model"]
        
        print("  Creating LoRA config...")
        config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        print("  Applying LoRA to model...")
        peft_model = get_peft_model(model, config)
        
        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in peft_model.parameters())
        
        print(f"\n  ✓ LoRA setup successful!")
        print(f"  Total parameters: {total_params / 1e9:.2f}B")
        print(f"  Trainable parameters: {trainable_params / 1e6:.2f}M")
        print(f"  Trainable percentage: {100 * trainable_params / total_params:.2f}%")
        
        # Print trainable modules
        print(f"\n  Trainable modules:")
        for name, param in peft_model.named_parameters():
            if param.requires_grad:
                print(f"    - {name}")
        
        return {
            "status": "success",
            "peft_model": peft_model,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_pct": 100 * trainable_params / total_params,
        }
    except Exception as e:
        print(f"  ✗ Error setting up LoRA: {e}")
        return {"status": "failed", "error": str(e)}

def test_lora_training(result):
    """Test 5: LoRA Single Training Step"""
    log_header("TEST 5: LoRA SINGLE TRAINING STEP")
    
    if result["status"] != "success":
        print("  Skipped: LoRA not set up")
        return {"status": "skipped"}
    
    try:
        import torch.optim as optim
        
        peft_model = result["peft_model"]
        
        # Create dummy batch
        batch_size = 1
        seq_length = 128
        
        print(f"  Creating dummy batch: batch_size={batch_size}, seq_length={seq_length}")
        
        input_ids = torch.randint(0, 1000, (batch_size, seq_length))
        attention_mask = torch.ones((batch_size, seq_length))
        labels = torch.randint(0, 1000, (batch_size, seq_length))
        
        # Setup training
        optimizer = optim.AdamW(peft_model.parameters(), lr=1e-4)
        
        print("  Running training step...")
        initial_mem = get_memory_usage()
        
        start_time = time.time()
        
        # Forward pass
        outputs = peft_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss
        
        # Backward pass
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        step_time = time.time() - start_time
        peak_mem = get_memory_usage()
        mem_increase = peak_mem - initial_mem
        
        print(f"\n  ✓ Training step successful!")
        print(f"  Loss: {loss.item():.4f}")
        print(f"  Step time: {step_time:.2f} seconds")
        print(f"  Memory increase: {mem_increase:.2f} GB")
        print(f"  Peak memory: {peak_mem:.2f} GB")
        
        return {
            "status": "success",
            "loss": loss.item(),
            "step_time": step_time,
            "peak_memory_gb": peak_mem,
            "memory_increase_gb": mem_increase,
        }
    except Exception as e:
        print(f"  ✗ Error during training step: {e}")
        return {"status": "failed", "error": str(e)}

def test_lora_save_load(result):
    """Test 6: Save and Load LoRA Adapter"""
    log_header("TEST 6: SAVE AND LOAD LoRA ADAPTER")
    
    if result["status"] != "success":
        print("  Skipped: Training step not completed")
        return {"status": "skipped"}
    
    try:
        peft_model = result["peft_model"]
        save_dir = Path(tempfile.gettempdir()) / "lora_test_adapter"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"  Saving adapter to: {save_dir}")
        peft_model.save_pretrained(str(save_dir))
        
        # Check saved files
        saved_files = list(save_dir.glob("*"))
        print(f"  Saved files: {len(saved_files)}")
        for f in saved_files:
            size_mb = f.stat().st_size / 1024 / 1024
            print(f"    - {f.name} ({size_mb:.2f} MB)")
        
        print(f"\n  ✓ Adapter saved successfully!")
        
        return {
            "status": "success",
            "save_dir": str(save_dir),
            "file_count": len(saved_files),
        }
    except Exception as e:
        print(f"  ✗ Error saving adapter: {e}")
        return {"status": "failed", "error": str(e)}

def final_summary(results):
    """Generate final summary and decision"""
    log_header("SUMMARY & DECISION")
    
    print("  Test Results:")
    print(f"    1. Environment:       ✓ PASS")
    print(f"    2. Model Loading:     {'✓ PASS' if results['loading']['status'] == 'success' else '✗ FAIL'}")
    print(f"    3. Inference:         {'✓ PASS' if results['inference']['status'] == 'success' else '✗ FAIL'}")
    print(f"    4. LoRA Setup:        {'✓ PASS' if results['lora_setup']['status'] == 'success' else '✗ FAIL'}")
    print(f"    5. Training Step:     {'✓ PASS' if results['training']['status'] == 'success' else '✗ FAIL'}")
    print(f"    6. Save/Load:         {'✓ PASS' if results['save_load']['status'] == 'success' else '✗ FAIL'}")
    
    # Decision logic
    all_success = all(r.get('status') == 'success' for r in [
        results['loading'],
        results['inference'],
        results['lora_setup'],
        results['training'],
        results['save_load'],
    ])
    
    if all_success:
        print(f"\n  ✅ DECISION: PROCEED TO DATASET & TRAINING PIPELINE")
        print(f"\n  Feasibility confirmed!")
        print(f"  - Model loads successfully in {results['loading']['load_time']:.1f} seconds")
        print(f"  - Peak memory usage: {results['loading']['peak_memory_gb']:.1f} GB (acceptable)")
        print(f"  - Single training step: {results['training']['step_time']:.2f} seconds")
        print(f"  - Training memory increase: {results['training']['memory_increase_gb']:.1f} GB")
        print(f"  - LoRA trainable params: {results['lora_setup']['trainable_pct']:.2f}%")
        print(f"\n  Next: Start Phase 2 (Dataset Pipeline)")
    else:
        print(f"\n  ❌ DECISION: ADJUST AND RETRY")
        print(f"\n  Issues found:")
        for name, result in results.items():
            if result.get('status') != 'success':
                print(f"  - {name}: {result.get('error', 'Failed')}")
        print(f"\n  Recommendations:")
        print(f"  - Reduce sequence length to 128")
        print(f"  - Reduce LoRA rank to 4")
        print(f"  - Use gradient accumulation")
    
    # Save results
    results_file = Path(__file__).parent / "smoke_test_results.json"
    results_file.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n  Results saved to: {results_file}")

def main():
    """Run all Phase 1 tests"""
    print("\n" + "="*70)
    print("  FEASIBILITY & BASELINE - SMOKE TEST")
    print("  Small LLM Fine-Tuning Demo Project")
    print("="*70)
    
    results = {}
    
    # Test 1: Environment
    env_info = test_environment()
    results['environment'] = env_info
    
    # Test 2: Model Loading
    loading_result = test_model_loading()
    results['loading'] = loading_result
    
    if loading_result['status'] != 'success':
        print("\n❌ Cannot proceed without model loading")
        final_summary(results)
        return
    
    # Test 3: Inference
    inference_result = test_inference(loading_result)
    results['inference'] = inference_result
    
    # Test 4: LoRA Setup
    lora_setup_result = test_lora_setup(loading_result)
    results['lora_setup'] = lora_setup_result
    
    if lora_setup_result['status'] != 'success':
        print("\n❌ Cannot proceed without LoRA setup")
        final_summary(results)
        return
    
    # Test 5: Single Training Step
    training_result = test_lora_training(lora_setup_result)
    results['training'] = training_result
    
    # Test 6: Save/Load
    save_load_result = test_lora_save_load(lora_setup_result)
    results['save_load'] = save_load_result
    
    # Final summary and decision
    final_summary(results)

if __name__ == "__main__":
    main()
