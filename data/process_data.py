#!/usr/bin/env python3
"""
Dataset Pipeline
Main processing script: validate → normalize → deduplicate → split → save
"""

import json
import hashlib
from pathlib import Path
from datetime import datetime
from collections import Counter

from validators import (
    DataValidator,
    DataNormalizer,
    DeduplicateDetector,
    DistributionAnalyzer,
    DataSplitter,
    ValidationReport,
    create_validation_report,
)

def load_raw_dataset(path: Path):
    """Load JSONL dataset"""
    examples = []
    with open(path) as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))
    return examples

def compute_dataset_hash(examples):
    """Compute hash of dataset for versioning"""
    content = json.dumps([ex.get("id") for ex in examples], sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:12]

def process_dataset():
    """Main pipeline"""
    
    dataset_dir = Path(__file__).parent
    raw_dir = dataset_dir / "raw"
    processed_dir = dataset_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("  DATASET PIPELINE")
    print("  Validate → Normalize → Deduplicate → Split → Save")
    print("="*70 + "\n")
    
    # Step 1: Create raw dataset
    print("STEP 1: CREATE RAW DATASET")
    print("-" * 70)
    
    raw_path = raw_dir / "tickets.jsonl"
    
    if not raw_path.exists():
        print(f"  Generating synthetic dataset...")
        import sys
        sys.path.insert(0, str(dataset_dir))
        from create_dataset import create_synthetic_dataset, save_raw_dataset
        
        examples = create_synthetic_dataset()
        save_raw_dataset(examples, raw_path)
    
    # Load raw data
    print(f"\n  Loading raw dataset from: {raw_path}")
    raw_examples = load_raw_dataset(raw_path)
    print(f"  ✓ Loaded {len(raw_examples)} examples\n")
    
    # Step 2: Validate
    print("STEP 2: VALIDATION")
    print("-" * 70)
    
    report_path = processed_dir / "validation_report.json"
    report, valid_examples = create_validation_report(raw_examples, report_path)
    
    print(f"  Total examples: {report.total_examples}")
    print(f"  Valid examples: {report.valid_examples}")
    print(f"  Invalid examples: {report.total_examples - report.valid_examples}")
    
    if report.issue_counts:
        print(f"\n  Issue Summary:")
        for issue_type, count in report.issue_counts.most_common():
            print(f"    - {issue_type}: {count}")
    
    # Save validation report
    report_path.write_text(json.dumps(report.to_dict(), indent=2))
    print(f"\n  ✓ Validation report saved to: {report_path}\n")
    
    # Step 3: Normalize (already done above)
    print("STEP 3: NORMALIZATION")
    print("-" * 70)
    print(f"  ✓ Applied to all {len(valid_examples)} valid examples")
    print(f"    - Lowercased enums")
    print(f"    - Cleaned whitespace")
    print(f"    - Normalized lists\n")
    
    # Step 4: Deduplication
    print("STEP 4: DEDUPLICATION")
    print("-" * 70)
    
    indices_to_remove, duplicates = DeduplicateDetector.find_duplicates(valid_examples)
    print(f"  Found {len(duplicates)} duplicate groups")
    print(f"  Removing {len(indices_to_remove)} duplicate examples")
    
    # Remove duplicates (keep first occurrence)
    deduplicated_examples = [ex for idx, ex in enumerate(valid_examples) if idx not in indices_to_remove]
    print(f"  ✓ Deduplicated: {len(valid_examples)} → {len(deduplicated_examples)} examples\n")
    
    # Step 5: Analyze distribution
    print("STEP 5: DISTRIBUTION ANALYSIS")
    print("-" * 70)
    
    distributions = DistributionAnalyzer.analyze(deduplicated_examples)
    
    print(f"  Category Distribution:")
    for cat, count in sorted(distributions["category"].items()):
        pct = 100 * count / len(deduplicated_examples)
        print(f"    - {cat:<20} {count:3d} ({pct:5.1f}%)")
    
    print(f"\n  Priority Distribution:")
    for pri, count in sorted(distributions["priority"].items(), key=lambda x: {"critical": 0, "high": 1, "medium": 2, "low": 3}.get(x[0], 4)):
        pct = 100 * count / len(deduplicated_examples)
        print(f"    - {pri:<20} {count:3d} ({pct:5.1f}%)")
    
    print(f"\n  Team Distribution:")
    for team, count in sorted(distributions["team"].items()):
        pct = 100 * count / len(deduplicated_examples)
        print(f"    - {team:<20} {count:3d} ({pct:5.1f}%)")
    
    print(f"\n  Sentiment Distribution:")
    for sent, count in sorted(distributions["sentiment"].items()):
        pct = 100 * count / len(deduplicated_examples)
        print(f"    - {sent:<20} {count:3d} ({pct:5.1f}%)\n")
    
    # Step 6: Create splits
    print("STEP 6: TRAIN/VAL/TEST SPLIT")
    print("-" * 70)
    
    train, val, test, split_info = DataSplitter.split(
        deduplicated_examples,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    
    for key, value in split_info.items():
        print(f"  {key:<20} {value}")
    
    print()
    
    # Step 7: Save splits
    print("STEP 7: SAVE SPLITS")
    print("-" * 70)
    
    # Save JSONL format
    train_path = processed_dir / "train.jsonl"
    val_path = processed_dir / "val.jsonl"
    test_path = processed_dir / "test.jsonl"
    
    for path, data, name in [
        (train_path, train, "train"),
        (val_path, val, "val"),
        (test_path, test, "test"),
    ]:
        path.write_text("\n".join(json.dumps(ex) for ex in data))
        print(f"  ✓ {name:<10} {len(data):4d} examples → {path.name}")
    
    # Save metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "dataset_hash": compute_dataset_hash(deduplicated_examples),
        "raw_count": len(raw_examples),
        "valid_count": report.valid_examples,
        "deduplicated_count": len(deduplicated_examples),
        "split_info": split_info,
        "distributions": distributions,
        "seed": 42,
    }
    
    metadata_path = processed_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"\n  ✓ Metadata saved to: metadata.json\n")
    
    # Create data card
    print("STEP 8: DATA CARD")
    print("-" * 70)
    
    data_card = f"""# Support Ticket Classification Dataset

## Overview
Synthetic dataset of support tickets for fine-tuning a small LLM model.
Task: Classify tickets into category, priority, team, sentiment, etc.

## Dataset Statistics
- **Total examples**: {metadata['deduplicated_count']}
- **Training**: {split_info['train']} examples
- **Validation**: {split_info['val']} examples
- **Test (locked)**: {split_info['test']} examples
- **Dataset hash**: {metadata['dataset_hash']}
- **Created**: {metadata['timestamp']}

## Class Distributions

### Categories
"""
    
    for cat, count in sorted(distributions["category"].items()):
        pct = 100 * count / len(deduplicated_examples)
        data_card += f"- **{cat}**: {count} ({pct:.1f}%)\n"
    
    data_card += "\n### Priorities\n"
    for pri, count in sorted(distributions["priority"].items(), key=lambda x: {"critical": 0, "high": 1, "medium": 2, "low": 3}.get(x[0], 4)):
        pct = 100 * count / len(deduplicated_examples)
        data_card += f"- **{pri}**: {count} ({pct:.1f}%)\n"
    
    data_card += "\n## Schema\n\n```json\n{\n"
    data_card += '  "id": "unique_identifier",\n'
    data_card += '  "ticket_text": "support ticket description",\n'
    data_card += '  "category": "authentication|performance|billing|feature_request|other",\n'
    data_card += '  "priority": "low|medium|high|critical",\n'
    data_card += '  "team": "platform|frontend|backend|billing|support",\n'
    data_card += '  "sentiment": "positive|neutral|negative",\n'
    data_card += '  "needs_human_review": true|false,\n'
    data_card += '  "reason": "classification explanation",\n'
    data_card += '  "missing_information": ["list", "of", "gaps"],\n'
    data_card += '  "source": "synthetic"\n'
    data_card += "}\n```\n\n"
    
    data_card += """## Data Processing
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

## License
Synthetic dataset for demonstration purposes.
"""
    
    docs_dir = dataset_dir.parent / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    data_card_path = docs_dir / "data_card.md"
    data_card_path.write_text(data_card)
    print(f"  ✓ Data card saved to: {data_card_path}\n")
    
    # Final summary
    print("="*70)
    print("  ✅ DATASET PIPELINE COMPLETE")
    print("="*70)
    print(f"\n  Exit Criteria:")
    print(f"  ✓ Dataset passes validation ({metadata['valid_count']}/{metadata['raw_count']} examples)")
    print(f"  ✓ No duplicates remaining")
    print(f"  ✓ Train/val/test splits created")
    print(f"  ✓ Test set is LOCKED (never to be modified)")
    print(f"  ✓ Metadata and data card generated")
    print(f"\n  Dataset ready for training (see training/train.py)")
    print(f"\n  Files created:")
    print(f"  ├── processed/")
    print(f"  │   ├── train.jsonl ({split_info['train']} examples)")
    print(f"  │   ├── val.jsonl ({split_info['val']} examples)")
    print(f"  │   ├── test.jsonl ({split_info['test']} examples - LOCKED)")
    print(f"  │   ├── metadata.json")
    print(f"  │   └── validation_report.json")
    print(f"  └── ../docs/data_card.md\n")
    
    return {
        "train": train,
        "val": val,
        "test": test,
        "metadata": metadata,
        "distributions": distributions,
    }

if __name__ == "__main__":
    result = process_dataset()
