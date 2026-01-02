#!/usr/bin/env python3
"""
Error Analysis Script for NER Model
Categorizes and analyzes errors from eval_errors_fast.json
"""

import json
from collections import defaultdict, Counter
from typing import List, Dict, Tuple
import sys

def load_errors(filepath: str) -> List[Dict]:
    """Load error cases from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)

def categorize_error(pred_entities: List, truth_entities: List) -> Dict[str, List]:
    """Categorize a single error case"""
    categories = {
        'boundary_errors': [],
        'type_confusion': [],
        'false_negatives': [],
        'false_positives': [],
        'exact_matches': []
    }
    
    pred_set = set((e[0], e[1]) for e in pred_entities)
    truth_set = set((e[0], e[1]) for e in truth_entities)
    
    # Find exact matches
    exact_matches = pred_set & truth_set
    categories['exact_matches'] = list(exact_matches)
    
    # Find false positives (predicted but not in truth)
    false_positives = pred_set - truth_set
    
    # Find false negatives (in truth but not predicted)
    false_negatives = truth_set - pred_set
    
    # Analyze false positives and false negatives for boundary vs type errors
    for fp_type, fp_value in false_positives:
        # Check if this is a boundary error (same type, similar value)
        is_boundary = False
        is_type_confusion = False
        
        for fn_type, fn_value in false_negatives:
            # Boundary error: same type, overlapping text
            if fp_type == fn_type and (fp_value in fn_value or fn_value in fp_value):
                categories['boundary_errors'].append({
                    'predicted': (fp_type, fp_value),
                    'truth': (fn_type, fn_value)
                })
                is_boundary = True
                break
            # Type confusion: different type, same or similar value
            elif fp_value == fn_value or fp_value in fn_value or fn_value in fp_value:
                categories['type_confusion'].append({
                    'predicted': (fp_type, fp_value),
                    'truth': (fn_type, fn_value)
                })
                is_type_confusion = True
                break
        
        if not is_boundary and not is_type_confusion:
            categories['false_positives'].append((fp_type, fp_value))
    
    # Remaining false negatives (not explained by boundary or type errors)
    explained_fns = set()
    for item in categories['boundary_errors'] + categories['type_confusion']:
        explained_fns.add(item['truth'])
    
    for fn in false_negatives:
        if fn not in explained_fns:
            categories['false_negatives'].append(fn)
    
    return categories

def analyze_all_errors(errors: List[Dict]) -> Dict:
    """Analyze all error cases and generate statistics"""
    stats = {
        'total_errors': len(errors),
        'boundary_errors': [],
        'type_confusion': [],
        'false_negatives': [],
        'false_positives': [],
        'entity_type_stats': defaultdict(lambda: {
            'boundary': 0, 'type_conf': 0, 'fn': 0, 'fp': 0
        }),
        'confusion_matrix': defaultdict(Counter),  # predicted -> truth counts
        'common_boundary_patterns': Counter(),
        'missing_entities': Counter(),
        'hallucinated_entities': Counter()
    }
    
    for error in errors:
        pred = error['prediction']['pred_entities']
        truth = error['prediction']['truth_entities']
        
        categories = categorize_error(pred, truth)
        
        # Aggregate boundary errors
        for be in categories['boundary_errors']:
            stats['boundary_errors'].append(be)
            entity_type = be['predicted'][0]
            stats['entity_type_stats'][entity_type]['boundary'] += 1
            
            # Track boundary patterns
            pred_val = be['predicted'][1]
            truth_val = be['truth'][1]
            if pred_val in truth_val:
                pattern = f"Missing suffix: '{truth_val.replace(pred_val, '')}'"
            elif truth_val in pred_val:
                pattern = f"Extra suffix: '{pred_val.replace(truth_val, '')}'"
            else:
                pattern = "Other boundary issue"
            stats['common_boundary_patterns'][pattern] += 1
        
        # Aggregate type confusion
        for tc in categories['type_confusion']:
            stats['type_confusion'].append(tc)
            pred_type = tc['predicted'][0]
            truth_type = tc['truth'][0]
            stats['entity_type_stats'][pred_type]['type_conf'] += 1
            stats['confusion_matrix'][pred_type][truth_type] += 1
        
        # Aggregate false negatives
        for fn in categories['false_negatives']:
            stats['false_negatives'].append(fn)
            stats['entity_type_stats'][fn[0]]['fn'] += 1
            stats['missing_entities'][fn[0]] += 1
        
        # Aggregate false positives
        for fp in categories['false_positives']:
            stats['false_positives'].append(fp)
            stats['entity_type_stats'][fp[0]]['fp'] += 1
            stats['hallucinated_entities'][fp[0]] += 1
    
    return stats

def print_report(stats: Dict):
    """Print comprehensive error analysis report"""
    print("=" * 80)
    print("NER MODEL ERROR ANALYSIS REPORT")
    print("=" * 80)
    print()
    
    print(f"Total Error Cases: {stats['total_errors']}")
    print()
    
    # Error category breakdown
    print("-" * 80)
    print("ERROR CATEGORY BREAKDOWN")
    print("-" * 80)
    total_boundary = len(stats['boundary_errors'])
    total_type_conf = len(stats['type_confusion'])
    total_fn = len(stats['false_negatives'])
    total_fp = len(stats['false_positives'])
    
    total_issues = total_boundary + total_type_conf + total_fn + total_fp
    
    print(f"Boundary Errors:      {total_boundary:4d} ({total_boundary/total_issues*100:5.1f}%)")
    print(f"Type Confusion:       {total_type_conf:4d} ({total_type_conf/total_issues*100:5.1f}%)")
    print(f"False Negatives:      {total_fn:4d} ({total_fn/total_issues*100:5.1f}%)")
    print(f"False Positives:      {total_fp:4d} ({total_fp/total_issues*100:5.1f}%)")
    print()
    
    # Boundary error patterns
    print("-" * 80)
    print("TOP BOUNDARY ERROR PATTERNS")
    print("-" * 80)
    for pattern, count in stats['common_boundary_patterns'].most_common(10):
        print(f"{count:4d}  {pattern}")
    print()
    
    # Type confusion matrix
    print("-" * 80)
    print("TYPE CONFUSION MATRIX (Top 15 Predicted → Truth)")
    print("-" * 80)
    confusion_pairs = []
    for pred_type, truth_counts in stats['confusion_matrix'].items():
        for truth_type, count in truth_counts.items():
            confusion_pairs.append((count, pred_type, truth_type))
    
    confusion_pairs.sort(reverse=True)
    for count, pred_type, truth_type in confusion_pairs[:15]:
        print(f"{count:4d}  {pred_type:12s} → {truth_type:12s}")
    print()
    
    # Missing entities by type
    print("-" * 80)
    print("MISSING ENTITIES BY TYPE (False Negatives)")
    print("-" * 80)
    for entity_type, count in stats['missing_entities'].most_common():
        print(f"{entity_type:12s}: {count:4d}")
    print()
    
    # Hallucinated entities by type
    print("-" * 80)
    print("HALLUCINATED ENTITIES BY TYPE (False Positives)")
    print("-" * 80)
    for entity_type, count in stats['hallucinated_entities'].most_common():
        print(f"{entity_type:12s}: {count:4d}")
    print()
    
    # Per-entity type statistics
    print("-" * 80)
    print("PER-ENTITY ERROR BREAKDOWN")
    print("-" * 80)
    print(f"{'Entity Type':<12} {'Boundary':>10} {'Type Conf':>10} {'False Neg':>10} {'False Pos':>10} {'Total':>10}")
    print("-" * 80)
    
    entity_totals = []
    for entity_type, counts in stats['entity_type_stats'].items():
        total = counts['boundary'] + counts['type_conf'] + counts['fn'] + counts['fp']
        entity_totals.append((total, entity_type, counts))
    
    entity_totals.sort(reverse=True)
    for total, entity_type, counts in entity_totals:
        print(f"{entity_type:<12} {counts['boundary']:>10} {counts['type_conf']:>10} "
              f"{counts['fn']:>10} {counts['fp']:>10} {total:>10}")
    print()
    
    # Sample boundary errors
    print("-" * 80)
    print("SAMPLE BOUNDARY ERRORS (First 10)")
    print("-" * 80)
    for i, be in enumerate(stats['boundary_errors'][:10], 1):
        pred_type, pred_val = be['predicted']
        truth_type, truth_val = be['truth']
        print(f"{i}. {pred_type}")
        print(f"   Predicted: '{pred_val}'")
        print(f"   Truth:     '{truth_val}'")
        print()
    
    # Sample type confusion errors
    print("-" * 80)
    print("SAMPLE TYPE CONFUSION ERRORS (First 10)")
    print("-" * 80)
    for i, tc in enumerate(stats['type_confusion'][:10], 1):
        pred_type, pred_val = tc['predicted']
        truth_type, truth_val = tc['truth']
        print(f"{i}. '{pred_val}'")
        print(f"   Predicted: {pred_type}")
        print(f"   Truth:     {truth_type}")
        print()

def generate_training_suggestions(stats: Dict) -> List[str]:
    """Generate specific training data suggestions based on errors"""
    suggestions = []
    
    # Boundary error suggestions
    if len(stats['boundary_errors']) > 0:
        suggestions.append("BOUNDARY ERRORS:")
        suggestions.append("- Add training examples with trailing punctuation: --, ', ., ;")
        suggestions.append("- Include examples with possessives: 's, s'")
        suggestions.append("- Add data augmentation for punctuation variations")
        suggestions.append("")
    
    # Type confusion suggestions
    confusion_pairs = []
    for pred_type, truth_counts in stats['confusion_matrix'].items():
        for truth_type, count in truth_counts.items():
            if count >= 5:  # Significant confusion
                confusion_pairs.append((count, pred_type, truth_type))
    
    if confusion_pairs:
        suggestions.append("TYPE CONFUSION ISSUES:")
        for count, pred_type, truth_type in sorted(confusion_pairs, reverse=True)[:5]:
            suggestions.append(f"- Add disambiguating examples for {pred_type} vs {truth_type} ({count} errors)")
        suggestions.append("")
    
    # Missing entity suggestions
    high_fn_entities = [(count, etype) for etype, count in stats['missing_entities'].items() if count >= 20]
    if high_fn_entities:
        suggestions.append("MISSING ENTITIES (High False Negatives):")
        for count, etype in sorted(high_fn_entities, reverse=True):
            suggestions.append(f"- Add more {etype} examples to training data ({count} missed)")
        suggestions.append("")
    
    # Hallucination suggestions
    high_fp_entities = [(count, etype) for etype, count in stats['hallucinated_entities'].items() if count >= 20]
    if high_fp_entities:
        suggestions.append("HALLUCINATED ENTITIES (High False Positives):")
        for count, etype in sorted(high_fp_entities, reverse=True):
            suggestions.append(f"- Add negative examples for {etype} (reduce over-prediction) ({count} hallucinated)")
        suggestions.append("")
    
    return suggestions

def main():
    if len(sys.argv) < 2:
        error_file = 'eval_errors_fast.json'
    else:
        error_file = sys.argv[1]
    
    print(f"Loading errors from {error_file}...")
    errors = load_errors(error_file)
    
    print(f"Analyzing {len(errors)} error cases...")
    stats = analyze_all_errors(errors)
    
    print_report(stats)
    
    print("=" * 80)
    print("TRAINING DATA IMPROVEMENT SUGGESTIONS")
    print("=" * 80)
    suggestions = generate_training_suggestions(stats)
    for suggestion in suggestions:
        print(suggestion)
    
    # Save detailed stats to JSON
    output_file = error_file.replace('.json', '_analysis.json')
    
    # Convert defaultdict and Counter to regular dict for JSON serialization
    stats_serializable = {
        'total_errors': stats['total_errors'],
        'boundary_error_count': len(stats['boundary_errors']),
        'type_confusion_count': len(stats['type_confusion']),
        'false_negative_count': len(stats['false_negatives']),
        'false_positive_count': len(stats['false_positives']),
        'boundary_patterns': dict(stats['common_boundary_patterns']),
        'confusion_matrix': {k: dict(v) for k, v in stats['confusion_matrix'].items()},
        'missing_entities': dict(stats['missing_entities']),
        'hallucinated_entities': dict(stats['hallucinated_entities']),
        'entity_type_stats': dict(stats['entity_type_stats'])
    }
    
    with open(output_file, 'w') as f:
        json.dump(stats_serializable, f, indent=2)
    
    print(f"\nDetailed statistics saved to: {output_file}")

if __name__ == '__main__':
    main()
