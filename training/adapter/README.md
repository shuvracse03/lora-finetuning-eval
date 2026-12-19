# LoRA Adapter: Support Ticket Classifier

LoRA adapter fine-tuned on top of [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) for support-ticket classification.

| | |
|---|---|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Adapter size | ~2.1 MB |
| LoRA rank / alpha | 8 / 16 |
| Target modules | `q_proj`, `v_proj` |
| Training examples | 14 |
| Epochs | 3 |
| Framework | PEFT 0.22.0 |

See [`training/config.json`](../config.json) for the full hyperparameter set and
[`docs/evaluation_report.md`](../../docs/evaluation_report.md) for how this adapter performed
against the base model on the held-out test set (it regressed — see the report for why).

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(base_model, "training/adapter")
```

**Note**: if you re-run [`training/train.py`](../train.py), `model.save_pretrained()`
will regenerate this file with Hugging Face's auto-generated model card template.
Restore this version afterward if you want the concise summary back.
