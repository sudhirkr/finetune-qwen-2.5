#!/usr/bin/env python3
"""
Test script to compare NER performance with and without boundary post-processing
"""

import json
from collections import defaultdict
from typing import Dict, List, Tuple


def calculate_metrics(results: List[Dict]) -> Dict:
    """Calculate NER metrics from results."""
    categories = [
        "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT",
        "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE",
        "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"
    ]
    
    stats = {cat: {"TP": 0, "FP": 0, "FN": 0} for cat in categories}
    
    for res in results:
        preds = set(res["pred_entities"])
        truth = set(res["truth_entities"])
        
        for cat in categories:
            cat_preds = {val for name, val in preds if name == cat}
            cat_truth = {val for name, val in truth if name == cat}
            
            tp_count = len(cat_preds & cat_truth)
            fp_count = len(cat_preds - cat_truth)
            fn_count = len(cat_truth - cat_preds)
            
            stats[cat]["TP"] += tp_count
            stats[cat]["FP"] += fp_count
            stats[cat]["FN"] += fn_count
    
    # Calculate overall metrics
    total_tp = sum(s["TP"] for s in stats.values())
    total_fp = sum(s["FP"] for s in stats.values())
    total_fn = sum(s["FN"] for s in stats.values())
    
    overall_prec = total_tp / (total_tp + total_fp + 1e-9)
    overall_rec = total_tp / (total_tp + total_fn + 1e-9)
    overall_f1 = 2 * overall_prec * overall_rec / (overall_prec + overall_rec + 1e-9)
    
    return {
        "stats": stats,
        "overall": {
            "precision": overall_prec,
            "recall": overall_rec,
            "f1": overall_f1,
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn
        }
    }


def compare_results(before_file: str, after_file: str):
    """Compare results before and after post-processing."""
    
    print("=" * 80)
    print("BOUNDARY POST-PROCESSING IMPACT ANALYSIS")
    print("=" * 80)
    print()
    
    # Load results
    print(f"Loading baseline results from: {before_file}")
    with open(before_file, 'r') as f:
        before_errors = json.load(f)
    
    # Extract just the predictions
    before_results = [e["prediction"] for e in before_errors]
    
    print(f"Loading post-processed results from: {after_file}")
    with open(after_file, 'r') as f:
        after_errors = json.load(f)
    
    after_results = [e["prediction"] for e in after_errors]
    
    # Calculate metrics
    print("\nCalculating metrics...")
    before_metrics = calculate_metrics(before_results)
    after_metrics = calculate_metrics(after_results)
    
    # Display comparison
    print("\n" + "=" * 80)
    print("OVERALL METRICS COMPARISON")
    print("=" * 80)
    
    print(f"\n{'Metric':<15} {'Before':<15} {'After':<15} {'Change':<15}")
    print("-" * 60)
    
    before_overall = before_metrics["overall"]
    after_overall = after_metrics["overall"]
    
    for metric in ["precision", "recall", "f1"]:
        before_val = before_overall[metric]
        after_val = after_overall[metric]
        change = after_val - before_val
        change_str = f"{change:+.1%}" if change != 0 else "0.0%"
        
        print(f"{metric.capitalize():<15} {before_val:>13.1%} {after_val:>13.1%} {change_str:>13}")
    
    print()
    print(f"{'TP':<15} {before_overall['tp']:>13} {after_overall['tp']:>13} {after_overall['tp'] - before_overall['tp']:>+13}")
    print(f"{'FP':<15} {before_overall['fp']:>13} {after_overall['fp']:>13} {after_overall['fp'] - before_overall['fp']:>+13}")
    print(f"{'FN':<15} {before_overall['fn']:>13} {after_overall['fn']:>13} {after_overall['fn'] - before_overall['fn']:>+13}")
    
    # Per-entity comparison
    print("\n" + "=" * 80)
    print("PER-ENTITY F1 SCORE COMPARISON")
    print("=" * 80)
    print(f"\n{'Entity':<15} {'Before F1':<15} {'After F1':<15} {'Change':<15}")
    print("-" * 60)
    
    improvements = []
    
    for cat in sorted(before_metrics["stats"].keys()):
        before_stats = before_metrics["stats"][cat]
        after_stats = after_metrics["stats"][cat]
        
        # Skip if no data
        if before_stats["TP"] + before_stats["FP"] + before_stats["FN"] == 0:
            continue
        
        # Calculate F1 scores
        before_tp = before_stats["TP"]
        before_fp = before_stats["FP"]
        before_fn = before_stats["FN"]
        before_prec = before_tp / (before_tp + before_fp + 1e-9)
        before_rec = before_tp / (before_tp + before_fn + 1e-9)
        before_f1 = 2 * before_prec * before_rec / (before_prec + before_rec + 1e-9)
        
        after_tp = after_stats["TP"]
        after_fp = after_stats["FP"]
        after_fn = after_stats["FN"]
        after_prec = after_tp / (after_tp + after_fp + 1e-9)
        after_rec = after_tp / (after_tp + after_fn + 1e-9)
        after_f1 = 2 * after_prec * after_rec / (after_prec + after_rec + 1e-9)
        
        change = after_f1 - before_f1
        change_str = f"{change:+.1%}" if change != 0 else "0.0%"
        
        print(f"{cat:<15} {before_f1:>13.1%} {after_f1:>13.1%} {change_str:>13}")
        
        if abs(change) > 0.001:  # Significant change
            improvements.append((cat, change, before_f1, after_f1))
    
    # Show biggest improvements
    print("\n" + "=" * 80)
    print("TOP IMPROVEMENTS")
    print("=" * 80)
    
    improvements.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n{'Entity':<15} {'Before':<15} {'After':<15} {'Improvement':<15}")
    print("-" * 60)
    
    for cat, change, before_f1, after_f1 in improvements[:10]:
        if change > 0:
            print(f"{cat:<15} {before_f1:>13.1%} {after_f1:>13.1%} {change:>+13.1%}")
    
    # Show biggest regressions
    if any(change < 0 for _, change, _, _ in improvements):
        print("\n" + "=" * 80)
        print("TOP REGRESSIONS (if any)")
        print("=" * 80)
        
        print(f"\n{'Entity':<15} {'Before':<15} {'After':<15} {'Change':<15}")
        print("-" * 60)
        
        for cat, change, before_f1, after_f1 in improvements[-5:]:
            if change < 0:
                print(f"{cat:<15} {before_f1:>13.1%} {after_f1:>13.1%} {change:>+13.1%}")
    
    # Error count comparison
    print("\n" + "=" * 80)
    print("ERROR COUNT COMPARISON")
    print("=" * 80)
    print(f"\nBefore post-processing: {len(before_errors)} error cases")
    print(f"After post-processing:  {len(after_errors)} error cases")
    print(f"Reduction:              {len(before_errors) - len(after_errors)} ({(len(before_errors) - len(after_errors))/len(before_errors)*100:.1f}%)")
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    f1_improvement = after_overall["f1"] - before_overall["f1"]
    
    if f1_improvement > 0:
        print(f"\n✓ Overall F1 Score improved by {f1_improvement:+.1%}")
        print(f"  Before: {before_overall['f1']:.1%}")
        print(f"  After:  {after_overall['f1']:.1%}")
    else:
        print(f"\n✗ Overall F1 Score changed by {f1_improvement:+.1%}")
    
    print(f"\n✓ True Positives: {after_overall['tp'] - before_overall['tp']:+d}")
    print(f"✓ False Positives: {after_overall['fp'] - before_overall['fp']:+d}")
    print(f"✓ False Negatives: {after_overall['fn'] - before_overall['fn']:+d}")
    
    print("\nBoundary post-processing successfully applied!")
    print("=" * 80)


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) == 3:
        before_file = sys.argv[1]
        after_file = sys.argv[2]
    else:
        before_file = "eval_errors_fast.json"
        after_file = "eval_errors_postprocessed.json"
    
    compare_results(before_file, after_file)
