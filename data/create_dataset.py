"""
Synthetic Dataset Generator
Create a synthetic demo dataset for support ticket classification.
"""

import json
from pathlib import Path
from typing import List, Dict, Any

def create_synthetic_dataset() -> List[Dict[str, Any]]:
    """Create a diverse synthetic dataset for ticket classification"""
    
    examples = [
        # Authentication issues
        {
            "id": "auth_001",
            "ticket_text": "Users cannot log in after the SSL certificate was rotated yesterday. All employees affected.",
            "category": "authentication",
            "priority": "critical",
            "team": "platform",
            "sentiment": "negative",
            "needs_human_review": False,
            "reason": "Certificate rotation broke authentication service.",
            "missing_information": ["error logs", "certificate details"],
            "source": "synthetic",
        },
        {
            "id": "auth_002",
            "ticket_text": "MFA code not accepting valid codes. Mobile app keeps rejecting authentication attempts.",
            "category": "authentication",
            "priority": "high",
            "team": "platform",
            "sentiment": "negative",
            "needs_human_review": True,
            "reason": "MFA validation logic may need investigation.",
            "missing_information": ["MFA error logs", "affected user count"],
            "source": "synthetic",
        },
        {
            "id": "auth_003",
            "ticket_text": "OAuth integration with Google no longer working. Getting 401 errors.",
            "category": "authentication",
            "priority": "high",
            "team": "backend",
            "sentiment": "negative",
            "needs_human_review": False,
            "reason": "OAuth integration needs troubleshooting.",
            "missing_information": ["exact error messages", "api keys verification"],
            "source": "synthetic",
        },
        
        # Performance issues
        {
            "id": "perf_001",
            "ticket_text": "Dashboard is very slow. Takes 15+ seconds to load. Database queries seem to be the bottleneck.",
            "category": "performance",
            "priority": "high",
            "team": "backend",
            "sentiment": "negative",
            "needs_human_review": False,
            "reason": "Database performance degradation reported.",
            "missing_information": ["query logs", "database metrics"],
            "source": "synthetic",
        },
        {
            "id": "perf_002",
            "ticket_text": "API response times increased from 200ms to 2000ms. Started after deployment.",
            "category": "performance",
            "priority": "critical",
            "team": "backend",
            "sentiment": "negative",
            "needs_human_review": False,
            "reason": "Performance regression after recent deployment.",
            "missing_information": ["deployment changes", "performance metrics"],
            "source": "synthetic",
        },
        {
            "id": "perf_003",
            "ticket_text": "Mobile app UI is laggy when scrolling. Lots of jank on older devices.",
            "category": "performance",
            "priority": "medium",
            "team": "frontend",
            "sentiment": "negative",
            "needs_human_review": True,
            "reason": "Frontend rendering performance needs investigation.",
            "missing_information": ["affected devices", "profiling data"],
            "source": "synthetic",
        },
        
        # Billing issues
        {
            "id": "billing_001",
            "ticket_text": "Invoice shows incorrect charges. We were billed for 10 seats but only purchased 5.",
            "category": "billing",
            "priority": "high",
            "team": "billing",
            "sentiment": "negative",
            "needs_human_review": True,
            "reason": "Billing calculation error needs manual review.",
            "missing_information": ["account number", "invoice date"],
            "source": "synthetic",
        },
        {
            "id": "billing_002",
            "ticket_text": "Payment failed but money was deducted. Need refund for duplicate charges.",
            "category": "billing",
            "priority": "high",
            "team": "billing",
            "sentiment": "negative",
            "needs_human_review": True,
            "reason": "Financial issue requires immediate investigation.",
            "missing_information": ["transaction IDs", "account details"],
            "source": "synthetic",
        },
        
        # Feature requests
        {
            "id": "feature_001",
            "ticket_text": "Would love to have dark mode for the dashboard. Many users are requesting this.",
            "category": "feature_request",
            "priority": "low",
            "team": "frontend",
            "sentiment": "positive",
            "needs_human_review": False,
            "reason": "User feature request for UI enhancement.",
            "missing_information": [],
            "source": "synthetic",
        },
        {
            "id": "feature_002",
            "ticket_text": "Need API for bulk user import. Currently have to add users one by one.",
            "category": "feature_request",
            "priority": "medium",
            "team": "backend",
            "sentiment": "neutral",
            "needs_human_review": False,
            "reason": "Enhancement request for user management workflow.",
            "missing_information": ["required format specs"],
            "source": "synthetic",
        },
        {
            "id": "feature_003",
            "ticket_text": "Export reports to PDF would be very useful. Currently can only view in browser.",
            "category": "feature_request",
            "priority": "low",
            "team": "frontend",
            "sentiment": "positive",
            "needs_human_review": False,
            "reason": "User convenience feature request.",
            "missing_information": [],
            "source": "synthetic",
        },
        
        # Other category
        {
            "id": "other_001",
            "ticket_text": "Account suspension for violations. Need details about what was violated.",
            "category": "other",
            "priority": "high",
            "team": "support",
            "sentiment": "negative",
            "needs_human_review": True,
            "reason": "Unclear issue requires support investigation.",
            "missing_information": ["account ID", "violation details"],
            "source": "synthetic",
        },
        {
            "id": "other_002",
            "ticket_text": "General question about how to migrate from old to new version.",
            "category": "other",
            "priority": "low",
            "team": "support",
            "sentiment": "neutral",
            "needs_human_review": False,
            "reason": "User inquiry about migration process.",
            "missing_information": ["current version", "target version"],
            "source": "synthetic",
        },
        
        # Additional examples for variety
        {
            "id": "auth_004",
            "ticket_text": "Login works for desktop but not mobile browser. Same credentials work on web app.",
            "category": "authentication",
            "priority": "medium",
            "team": "platform",
            "sentiment": "negative",
            "needs_human_review": False,
            "reason": "Platform-specific authentication issue.",
            "missing_information": ["browser/version", "mobile OS"],
            "source": "synthetic",
        },
        {
            "id": "perf_004",
            "ticket_text": "Great! Performance has improved significantly after the latest update. Very snappy now.",
            "category": "performance",
            "priority": "low",
            "team": "backend",
            "sentiment": "positive",
            "needs_human_review": False,
            "reason": "Positive feedback on performance improvements.",
            "missing_information": [],
            "source": "synthetic",
        },
        {
            "id": "billing_003",
            "ticket_text": "Thank you for fixing the billing issue. The refund has been processed successfully.",
            "category": "billing",
            "priority": "low",
            "team": "billing",
            "sentiment": "positive",
            "needs_human_review": False,
            "reason": "Issue resolution acknowledgement.",
            "missing_information": [],
            "source": "synthetic",
        },
        {
            "id": "feature_004",
            "ticket_text": "Any plans to support single sign-on with SAML? Our enterprise needs this.",
            "category": "feature_request",
            "priority": "medium",
            "team": "backend",
            "sentiment": "neutral",
            "needs_human_review": False,
            "reason": "Enterprise feature request.",
            "missing_information": ["SAML version", "IdP"],
            "source": "synthetic",
        },
        {
            "id": "other_003",
            "ticket_text": "Account migration request from old domain to new company domain.",
            "category": "other",
            "priority": "medium",
            "team": "support",
            "sentiment": "neutral",
            "needs_human_review": True,
            "reason": "Account management task requiring manual processing.",
            "missing_information": ["old account ID", "new domain"],
            "source": "synthetic",
        },
        {
            "id": "auth_005",
            "ticket_text": "LDAP sync stopped working. Some users can't authenticate. Need urgent fix.",
            "category": "authentication",
            "priority": "critical",
            "team": "platform",
            "sentiment": "negative",
            "needs_human_review": False,
            "reason": "Critical directory service integration failure.",
            "missing_information": ["LDAP error logs", "affected user count"],
            "source": "synthetic",
        },
        {
            "id": "perf_005",
            "ticket_text": "Report generation taking 30 minutes. Should be faster. Lots of data to process.",
            "category": "performance",
            "priority": "medium",
            "team": "backend",
            "sentiment": "negative",
            "needs_human_review": True,
            "reason": "Query optimization may be needed for large dataset processing.",
            "missing_information": ["data volume", "query details"],
            "source": "synthetic",
        },
        {
            "id": "feature_005",
            "ticket_text": "Need ability to schedule reports to email. Currently manual process.",
            "category": "feature_request",
            "priority": "medium",
            "team": "backend",
            "sentiment": "neutral",
            "needs_human_review": False,
            "reason": "Workflow automation feature request.",
            "missing_information": ["frequency options needed"],
            "source": "synthetic",
        },
    ]
    
    return examples

def save_raw_dataset(examples: List[Dict[str, Any]], output_path: Path):
    """Save raw dataset as JSONL"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(ex) for ex in examples)
    )
    print(f"✓ Saved {len(examples)} examples to {output_path}")
    return len(examples)

if __name__ == "__main__":
    dataset_dir = Path(__file__).parent
    
    # Generate dataset
    examples = create_synthetic_dataset()
    
    # Save
    raw_path = dataset_dir / "raw" / "tickets.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    
    save_raw_dataset(examples, raw_path)
    
    print(f"\nDataset Summary:")
    print(f"  Total examples: {len(examples)}")
    
    # Show distribution
    from collections import Counter
    categories = Counter(ex["category"] for ex in examples)
    priorities = Counter(ex["priority"] for ex in examples)
    
    print(f"\n  Categories:")
    for cat, count in sorted(categories.items()):
        print(f"    - {cat}: {count}")
    
    print(f"\n  Priorities:")
    for pri, count in sorted(priorities.items()):
        print(f"    - {pri}: {count}")
