# Model Card: Support Ticket Classifier

## Model Details

| | |
|---|---|
| **Base model** | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (0.5B params, ~2.8 GB fp32) |
| **Fine-tuning method** | LoRA (rank 8, alpha 16, dropout 0.05) on `q_proj`/`v_proj` |
| **Adapter size** | 2.07 MB |
| **Trainable params** | ~0.07% of base model |
| **Hardware** | CPU only (no GPU required) |
| **Training time** | ~2.5 minutes (3 epochs, 14 examples) |
| **Task** | Support ticket classification into category / priority / team / sentiment |

Full hyperparameters: [`training/config.json`](../training/config.json).
Adapter weights: [`training/adapter/`](../training/adapter).

## Intended Use

- **Primary use**: Educational demonstration of the end-to-end LoRA fine-tuning
  workflow — dataset curation, training, rigorous evaluation, and serving.
- **Not intended for**: production ticket routing, use on real customer data, or
  any decision with real-world consequences. See [Limitations](#limitations).

## Training Data

21 synthetic support tickets (14 train / 3 validation / 4 test, seed=42).
Full details in the [data card](data_card.md).

**This is the headline limitation of this project**: 21 examples is roughly
23,000x smaller than the model's parameter count. That ratio is far below what
is needed for an LLM to learn a generalizable signal, and the evaluation
results below confirm it.

## Evaluation

Measured on a locked, 4-example held-out test set, comparing the base model to
base + LoRA adapter (same prompts, same decoding settings):

| Metric | Base model | Fine-tuned | Delta |
|---|---|---|---|
| Accuracy | 75% (3/4) | 50% (2/4) | **-25 pts** |
| Macro F1 (on parsed predictions) | 1.00 | 1.00 | 0 |
| Parseable predictions | 3/4 | 2/4 | -1 |

**The fine-tuned model regressed.** Full breakdown, per-example analysis, and
root-cause discussion: [`docs/evaluation_report.md`](evaluation_report.md).

Reproduce with:
```bash
python evaluation/evaluate.py
```

## Limitations

1. **Training set is too small to fine-tune reliably.** 14 examples cannot
   teach a 500M-parameter model a generalizable classification rule; the model
   overfits to specific phrasings instead. This is the primary finding of the
   project, not a bug to be patched.
2. **Outputs are free-form text, not structured JSON.** The category is
   extracted from generated text via keyword matching
   (`api/app/inference.py::extract_category`), which is a reasonable
   evaluation heuristic but not production-grade output parsing.
3. **CPU inference is slow.** Roughly 1–2 seconds per prediction on a modest
   CPU; not suitable for high-throughput or low-latency production traffic.
4. **No calibrated confidence.** The API reports a binary confidence
   (1.0 if a category was found in the text, else a fallback), not a
   probability from the model.
5. **Synthetic, narrow data.** The 5 categories and their phrasing were
   authored by hand and don't reflect the diversity of real support tickets.

## What It Would Take to Fix the Regression

Documented for completeness, not implemented here (out of scope for a focused
demo):
- 100–500+ labeled examples per category, de-duplicated against the test set
- Lower learning rate (e.g. 1e-5 instead of 1e-4) and/or lower LoRA rank
- A single epoch, or early stopping on validation loss instead of a fixed
  epoch count
- k-fold cross-validation given the small data regime
- A training/inference prompt format that reliably emits a parseable label
  (e.g. constrained decoding or a JSON schema) instead of free text

## Citation

This is a personal portfolio/demo project, not a published model. No citation
is required for reuse; see [LICENSE](../LICENSE).
