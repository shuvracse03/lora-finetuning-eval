# Support Ticket Classification Dataset

## Overview
Synthetic dataset of support tickets for fine-tuning a small LLM model.
Task: Classify tickets into category, priority, team, sentiment, etc.

## Dataset Statistics
- **Total examples**: 21
- **Training**: 14 examples
- **Validation**: 3 examples
- **Test (locked)**: 4 examples
- **Dataset hash**: 7272e7d799eb
- **Created**: 2026-12-18T22:26:01.167243

## Class Distributions

### Categories
- **authentication**: 5 (23.8%)
- **billing**: 3 (14.3%)
- **feature_request**: 5 (23.8%)
- **other**: 3 (14.3%)
- **performance**: 5 (23.8%)

### Priorities
- **critical**: 3 (14.3%)
- **high**: 6 (28.6%)
- **medium**: 7 (33.3%)
- **low**: 5 (23.8%)

## Schema

```json
{
  "id": "unique_identifier",
  "ticket_text": "support ticket description",
  "category": "authentication|performance|billing|feature_request|other",
  "priority": "low|medium|high|critical",
  "team": "platform|frontend|backend|billing|support",
  "sentiment": "positive|neutral|negative",
  "needs_human_review": true|false,
  "reason": "classification explanation",
  "missing_information": ["list", "of", "gaps"],
  "source": "synthetic"
}
```

## Data Processing
1. ✓ Validation: All required fields present and valid types
2. ✓ Normalization: Lowercased enums, cleaned whitespace
3. ✓ Deduplication: Removed exact duplicates
4. ✓ Splitting: 70/15/15 train/val/test with seed=42

## Leakage Prevention
- Test set is locked and never used for tuning
- Train/val/test split by random shuffle with fixed seed
- No duplicates across splits

## Known Issues
None

## Reproducing

```bash
python data/create_dataset.py   # generates data/raw/tickets.jsonl
python data/process_data.py     # validates, dedupes, splits -> data/processed/
```

## License
Synthetic dataset for demonstration purposes.
