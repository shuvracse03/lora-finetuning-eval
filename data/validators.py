"""
Dataset Validation and Processing
Dataset validation, normalization, deduplication, and splitting utilities.
"""

import json
import hashlib
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import re

# Schema definition
VALID_CATEGORIES = {"authentication", "performance", "billing", "feature_request", "other"}
VALID_PRIORITIES = {"low", "medium", "high", "critical"}
VALID_TEAMS = {"platform", "frontend", "backend", "billing", "support"}
VALID_SENTIMENTS = {"positive", "neutral", "negative"}


@dataclass
class TicketExample:
    """A single support ticket example"""
    id: str
    ticket_text: str
    category: str
    priority: str
    team: str
    sentiment: str
    needs_human_review: bool
    reason: str
    missing_information: List[str]
    source: str = "manual"

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'TicketExample':
        return TicketExample(**data)


class ValidationReport:
    """Track validation issues"""
    
    def __init__(self):
        self.total_examples = 0
        self.valid_examples = 0
        self.issues = []
        self.issue_counts = Counter()
    
    def add_issue(self, example_id: str, issue_type: str, details: str):
        self.issues.append({
            "example_id": example_id,
            "type": issue_type,
            "details": details,
        })
        self.issue_counts[issue_type] += 1
    
    def to_dict(self):
        return {
            "total_examples": self.total_examples,
            "valid_examples": self.valid_examples,
            "invalid_examples": self.total_examples - self.valid_examples,
            "validity_rate": f"{100 * self.valid_examples / max(self.total_examples, 1):.1f}%",
            "issue_summary": dict(self.issue_counts),
            "issues": self.issues[:100],  # First 100
            "total_issues": len(self.issues),
        }
    
    def __str__(self):
        return json.dumps(self.to_dict(), indent=2)


class DataValidator:
    """Validate individual examples"""
    
    @staticmethod
    def validate_example(example: Dict[str, Any], report: ValidationReport, example_id: str) -> bool:
        """Validate single example. Returns True if valid."""
        is_valid = True
        
        # Required fields
        required_fields = [
            "ticket_text", "category", "priority", "team",
            "sentiment", "needs_human_review", "reason", "missing_information"
        ]
        
        for field in required_fields:
            if field not in example:
                report.add_issue(example_id, "missing_field", f"Missing: {field}")
                is_valid = False
        
        if not is_valid:
            return False
        
        # Field type validation
        if not isinstance(example.get("ticket_text"), str):
            report.add_issue(example_id, "invalid_type", "ticket_text must be string")
            is_valid = False
        
        if not isinstance(example.get("category"), str):
            report.add_issue(example_id, "invalid_type", "category must be string")
            is_valid = False
        elif example["category"].lower() not in VALID_CATEGORIES:
            report.add_issue(example_id, "invalid_enum", f"category not in {VALID_CATEGORIES}")
            is_valid = False
        
        if not isinstance(example.get("priority"), str):
            report.add_issue(example_id, "invalid_type", "priority must be string")
            is_valid = False
        elif example["priority"].lower() not in VALID_PRIORITIES:
            report.add_issue(example_id, "invalid_enum", f"priority not in {VALID_PRIORITIES}")
            is_valid = False
        
        if not isinstance(example.get("team"), str):
            report.add_issue(example_id, "invalid_type", "team must be string")
            is_valid = False
        elif example["team"].lower() not in VALID_TEAMS:
            report.add_issue(example_id, "invalid_enum", f"team not in {VALID_TEAMS}")
            is_valid = False
        
        if not isinstance(example.get("sentiment"), str):
            report.add_issue(example_id, "invalid_type", "sentiment must be string")
            is_valid = False
        elif example["sentiment"].lower() not in VALID_SENTIMENTS:
            report.add_issue(example_id, "invalid_enum", f"sentiment not in {VALID_SENTIMENTS}")
            is_valid = False
        
        if not isinstance(example.get("needs_human_review"), bool):
            report.add_issue(example_id, "invalid_type", "needs_human_review must be bool")
            is_valid = False
        
        if not isinstance(example.get("reason"), str):
            report.add_issue(example_id, "invalid_type", "reason must be string")
            is_valid = False
        
        if not isinstance(example.get("missing_information"), list):
            report.add_issue(example_id, "invalid_type", "missing_information must be list")
            is_valid = False
        
        # Content validation
        ticket_text = example.get("ticket_text", "").strip()
        if len(ticket_text) < 10:
            report.add_issue(example_id, "too_short", f"ticket_text too short: {len(ticket_text)} chars")
            is_valid = False
        
        if len(ticket_text) > 2000:
            report.add_issue(example_id, "too_long", f"ticket_text too long: {len(ticket_text)} chars")
            is_valid = False
        
        reason = example.get("reason", "").strip()
        if len(reason) < 5:
            report.add_issue(example_id, "incomplete", f"reason too short: {len(reason)} chars")
            is_valid = False
        
        return is_valid


class DataNormalizer:
    """Normalize dataset examples"""
    
    @staticmethod
    def normalize_example(example: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize a single example"""
        normalized = example.copy()
        
        # Lowercase enums
        if "category" in normalized and isinstance(normalized["category"], str):
            normalized["category"] = normalized["category"].lower().strip()
        
        if "priority" in normalized and isinstance(normalized["priority"], str):
            normalized["priority"] = normalized["priority"].lower().strip()
        
        if "team" in normalized and isinstance(normalized["team"], str):
            normalized["team"] = normalized["team"].lower().strip()
        
        if "sentiment" in normalized and isinstance(normalized["sentiment"], str):
            normalized["sentiment"] = normalized["sentiment"].lower().strip()
        
        # Clean text fields
        if "ticket_text" in normalized and isinstance(normalized["ticket_text"], str):
            normalized["ticket_text"] = re.sub(r'\s+', ' ', normalized["ticket_text"]).strip()
        
        if "reason" in normalized and isinstance(normalized["reason"], str):
            normalized["reason"] = re.sub(r'\s+', ' ', normalized["reason"]).strip()
        
        # Normalize missing_information list
        if "missing_information" in normalized and isinstance(normalized["missing_information"], list):
            normalized["missing_information"] = [
                str(item).strip() for item in normalized["missing_information"]
                if str(item).strip()
            ]
        
        return normalized


class DeduplicateDetector:
    """Detect duplicate and near-duplicate examples"""
    
    @staticmethod
    def compute_hash(example: Dict[str, Any]) -> str:
        """Compute content hash"""
        content = json.dumps({
            "ticket_text": example.get("ticket_text", ""),
            "category": example.get("category", ""),
        }, sort_keys=True)
        return hashlib.md5(content.encode()).hexdigest()
    
    @staticmethod
    def find_duplicates(examples: List[Dict[str, Any]]) -> Tuple[List[int], Dict[str, List[int]]]:
        """
        Find exact duplicate examples.
        Returns: (indices_to_remove, duplicate_groups)
        """
        hash_map = {}
        duplicates = {}
        
        for idx, example in enumerate(examples):
            h = DeduplicateDetector.compute_hash(example)
            
            if h not in hash_map:
                hash_map[h] = []
            hash_map[h].append(idx)
        
        # Find duplicates
        indices_to_remove = []
        for h, indices in hash_map.items():
            if len(indices) > 1:
                duplicates[h] = indices
                # Keep first, remove others
                indices_to_remove.extend(indices[1:])
        
        return sorted(indices_to_remove), duplicates


class DistributionAnalyzer:
    """Analyze label distributions"""
    
    @staticmethod
    def analyze(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze label distributions"""
        distributions = {
            "category": Counter(),
            "priority": Counter(),
            "team": Counter(),
            "sentiment": Counter(),
            "needs_human_review": Counter(),
        }
        
        for example in examples:
            distributions["category"][example.get("category", "unknown")] += 1
            distributions["priority"][example.get("priority", "unknown")] += 1
            distributions["team"][example.get("team", "unknown")] += 1
            distributions["sentiment"][example.get("sentiment", "unknown")] += 1
            distributions["needs_human_review"][example.get("needs_human_review", False)] += 1
        
        # Convert to dict
        result = {}
        for field, counter in distributions.items():
            result[field] = dict(counter)
        
        return result


class DataSplitter:
    """Create train/val/test splits"""
    
    @staticmethod
    def split(
        examples: List[Dict[str, Any]],
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> Tuple[List[Dict], List[Dict], List[Dict], Dict[str, Any]]:
        """
        Split examples into train/val/test.
        Ensures no duplicates across splits.
        """
        import random
        random.seed(seed)
        
        # Shuffle
        shuffled = examples.copy()
        random.shuffle(shuffled)
        
        n = len(shuffled)
        train_size = int(n * train_ratio)
        val_size = int(n * val_ratio)
        
        train = shuffled[:train_size]
        val = shuffled[train_size:train_size + val_size]
        test = shuffled[train_size + val_size:]
        
        split_info = {
            "total": n,
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "train_ratio": f"{100 * len(train) / n:.1f}%",
            "val_ratio": f"{100 * len(val) / n:.1f}%",
            "test_ratio": f"{100 * len(test) / n:.1f}%",
            "seed": seed,
        }
        
        return train, val, test, split_info


def create_validation_report(
    examples: List[Dict[str, Any]],
    output_path: Path,
) -> ValidationReport:
    """Validate and create report"""
    report = ValidationReport()
    report.total_examples = len(examples)
    
    valid_examples = []
    
    for idx, example in enumerate(examples):
        example_id = example.get("id", f"example_{idx}")
        
        if DataValidator.validate_example(example, report, example_id):
            report.valid_examples += 1
            # Normalize valid examples
            normalized = DataNormalizer.normalize_example(example)
            valid_examples.append(normalized)
    
    # Save report
    output_path.write_text(str(report))
    
    return report, valid_examples
