# Support Ticket Classifier — LoRA Fine-Tuning on CPU

A small, honest, end-to-end demonstration of fine-tuning an LLM: curate a
dataset, train a LoRA adapter on CPU, evaluate it rigorously against a locked
test set, and serve both models behind a REST API.

**Headline result**: the fine-tuned model *regressed* against the base model
(50% vs. 75% accuracy on a 4-example held-out test set). The project keeps
that result and explains why, rather than hiding it — see
[`docs/evaluation_report.md`](docs/evaluation_report.md) for the full
root-cause analysis. The point of this repo is the *methodology*
(baseline → locked test set → honest comparison), not a cherry-picked
accuracy number.

## Why this project

Most fine-tuning demos skip straight to "we fine-tuned X and it got better."
This one instead shows the full discipline that production ML work requires:
a feasibility check before committing to training, a dataset with a locked
test split, a baseline to compare against, and an evaluation that reports
regressions as readily as improvements. CPU-only training and a 0.5B model
keep the whole loop reproducible on a laptop in minutes.

## Results at a glance

| Metric | Base model | Fine-tuned (LoRA) | Delta |
|---|---|---|---|
| Accuracy (4-example test set) | 75% (3/4) | 50% (2/4) | **-25 pts** |
| Macro F1 (on parsed predictions) | 1.00 | 1.00 | 0 |

**Why it regressed**: 21 total examples (14 train) is ~23,000x smaller than
the model's 500M parameters — far below what's needed to teach a
generalizable rule, so the adapter overfit to specific training phrasings
instead. Full analysis, per-example breakdown, and what it would take to fix
it: [`docs/evaluation_report.md`](docs/evaluation_report.md).

## Project layout

```
.
├── data/                   # Dataset creation, validation, and splits
│   ├── create_dataset.py   #   generates data/raw/tickets.jsonl
│   ├── process_data.py     #   validate → dedupe → split → data/processed/
│   ├── validators.py       #   validation/normalization/splitting logic
│   ├── raw/                #   synthetic source tickets
│   └── processed/          #   train/val/test splits + metadata (test is locked)
│
├── training/                # LoRA fine-tuning
│   ├── train.py             #   trains the adapter, writes config.json
│   ├── config.json          #   hyperparameters + training results
│   └── adapter/              #   trained LoRA weights (2 MB)
│
├── evaluation/               # Base vs. fine-tuned comparison
│   ├── evaluate.py           #   runs both models on the locked test set
│   └── results/              #   metrics + per-example predictions
│
├── api/                      # FastAPI inference service
│   ├── app/                  #   main.py, inference.py, schemas.py
│   ├── tests/                #   pytest suite (19 tests)
│   └── run_server.sh         #   local dev server
│
├── scripts/
│   └── smoke_test.py          # Phase-0 feasibility check (CPU RAM/speed)
│
├── docs/
│   ├── data_card.md            # dataset composition, schema, leakage controls
│   ├── model_card.md           # capabilities, limitations, intended use
│   └── evaluation_report.md    # full results + root-cause analysis
│
└── requirements.txt
```

## The task

Classify a support ticket's free-text description into a category, priority,
team, and sentiment:

```
Input:  "Users cannot log in after the SSL certificate was rotated yesterday."
Output: category=authentication, priority=high, team=platform, sentiment=negative
```

5 categories: `authentication`, `performance`, `billing`, `feature_request`, `other`.

## Quick start

Requires Python 3.10+. CPU only — no GPU needed.

```bash
python -m venv .venv
source .venv/bin/activate        # .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 1. Regenerate the dataset (optional — committed under `data/`)

```bash
python data/process_data.py
```

### 2. Train the LoRA adapter (optional — a trained adapter is committed under `training/adapter/`)

```bash
python training/train.py
```

Takes ~2.5 minutes on a modern CPU; peak RAM ~3 GB.

### 3. Evaluate base vs. fine-tuned

```bash
python evaluation/evaluate.py
```

Writes `evaluation/results/evaluation_results.json` and prints a side-by-side
comparison.

### 4. Serve both models via the API

```bash
cd api
./run_server.sh
```

Then open **http://localhost:8000/docs** for interactive Swagger docs, or:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"ticket_text": "Dashboard is very slow and takes 15+ seconds to load."}'
```

### 5. Run the API test suite

```bash
cd api
pytest tests/ -v
```

19 tests covering health checks, model info, single/batch prediction,
validation, and error handling — all passing against the current adapter.

## Model & data details

- **Base model**: [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
  (0.5B params, ~2.8 GB fp32) — chosen specifically to fit comfortably in
  CPU RAM and keep the whole loop fast to iterate on.
- **Fine-tuning**: LoRA, rank 8 / alpha 16, on `q_proj`/`v_proj`, 3 epochs,
  batch size 1. Adapter is 2 MB and loads independently of the base model.
- **Dataset**: 21 synthetic support tickets (14 train / 3 val / 4 test,
  seed 42). Test split is locked after creation and never used for tuning.

Full details: [`docs/data_card.md`](docs/data_card.md) and
[`docs/model_card.md`](docs/model_card.md).

## Honest limitations

- The training set (14 examples) is far too small to reliably fine-tune a
  500M-parameter model — this is the project's central, intentional finding,
  not an oversight.
- Model outputs are free-form text; categories are recovered via keyword
  matching, not constrained decoding or structured output.
- CPU inference is ~1-2s/request — not built for production throughput.
- The dataset is small and synthetic, authored by hand rather than sampled
  from real tickets.

See [`docs/model_card.md`](docs/model_card.md#limitations) for the complete list
and what it would take to actually fix the regression.

## Tech stack

PyTorch · Hugging Face Transformers · PEFT (LoRA) · FastAPI · Pydantic v2 ·
scikit-learn · pytest

## License

[MIT](LICENSE)
