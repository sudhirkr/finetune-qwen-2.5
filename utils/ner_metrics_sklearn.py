#!/usr/bin/env python3
"""
Helper function to calculate NER metrics using sklearn
Can be imported into the main inference script
"""

from sklearn.metrics import classification_report, precision_recall_fscore_support
from collections import defaultdict
from typing import List, Dict, Tuple
from tqdm import tqdm


def calculate_ner_metrics_sklearn(eval_results: List[Dict], subset: List[Dict] = None) -> Dict:
    """
    Calculate NER metrics using sklearn's classification_report.
    
    Args:
        eval_results: List of dicts with 'pred_entities' and 'truth_entities'
        subset: Optional list of original examples for error tracking
        
    Returns:
        Dict with metrics and errors
    """
    
    all_true_labels = []
    all_pred_labels = []
    errors = []
    
    # OntoNotes entity types
    categories = [
        "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT",
        "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE",
        "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"
    ]
    
    print("\nPreparing data for sklearn metrics...")
    
    # Collect all entity instances with their labels
    for i, res in enumerate(tqdm(eval_results, desc="Processing results")):
        pred_entities = res["pred_entities"]
        truth_entities = res["truth_entities"]
        
        # Create a mapping of entity values to their types
        pred_dict = defaultdict(list)
        truth_dict = defaultdict(list)
        
        for entity_type, entity_value in pred_entities:
            pred_dict[entity_value].append(entity_type)
        
        for entity_type, entity_value in truth_entities:
            truth_dict[entity_value].append(entity_type)
        
        # Get all unique entity values from both pred and truth
        all_entity_values = set(pred_dict.keys()) | set(truth_dict.keys())
        
        # For each entity value, add to labels
        for entity_value in all_entity_values:
            # Get the entity types (could be multiple if duplicates)
            pred_types = pred_dict.get(entity_value, [])
            truth_types = truth_dict.get(entity_value, [])
            
            # Handle multiple occurrences by pairing them up
            max_len = max(len(pred_types), len(truth_types))
            for j in range(max_len):
                pred_label = pred_types[j] if j < len(pred_types) else "O"  # O for "Outside" (no entity)
                truth_label = truth_types[j] if j < len(truth_types) else "O"
                
                all_pred_labels.append(pred_label)
                all_true_labels.append(truth_label)
        
        # Track errors
        if set(pred_entities) != set(truth_entities):
            error_entry = {
                "index": i,
                "prediction": res,
            }
            if subset:
                error_entry["ground_truth"] = subset[i]
            errors.append(error_entry)
    
    # Get unique labels (excluding 'O' for cleaner report)
    labels = sorted(set(all_true_labels + all_pred_labels) - {'O'})
    
    # Generate classification report as dict
    report_dict = classification_report(
        all_true_labels, 
        all_pred_labels,
        labels=labels,
        target_names=labels,
        digits=3,
        zero_division=0,
        output_dict=True
    )
    
    # Get overall metrics (micro-average)
    precision_micro, recall_micro, f1_micro, support_micro = precision_recall_fscore_support(
        all_true_labels,
        all_pred_labels,
        labels=labels,
        average='micro',
        zero_division=0
    )
    
    # Calculate total support (number of true entity instances)
    total_support = sum(1 for label in all_true_labels if label != 'O')
    
    # Get macro-average
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        all_true_labels,
        all_pred_labels,
        labels=labels,
        average='macro',
        zero_division=0
    )
    
    return {
        'report_dict': report_dict,
        'micro_avg': {
            'precision': precision_micro,
            'recall': recall_micro,
            'f1': f1_micro,
            'support': total_support
        },
        'macro_avg': {
            'precision': precision_macro,
            'recall': recall_macro,
            'f1': f1_macro
        },
        'errors': errors,
        'labels': labels
    }


def print_ner_metrics(metrics: Dict):
    """
    Pretty print NER metrics from calculate_ner_metrics_sklearn output.
    
    Args:
        metrics: Dict returned from calculate_ner_metrics_sklearn
    """
    
    print("\n" + "="*80)
    print("NER CLASSIFICATION REPORT (sklearn)")
    print("="*80)
    print()
    
    # Print header
    print(f"{'Entity':<15} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("-" * 80)
    
    # Print per-entity metrics
    report_dict = metrics['report_dict']
    for label in metrics['labels']:
        if label in report_dict:
            stats = report_dict[label]
            print(f"{label:<15} {stats['precision']:>9.1%} {stats['recall']:>9.1%} "
                  f"{stats['f1-score']:>9.1%} {int(stats['support']):>10}")
    
    print("-" * 80)
    
    # Print macro average
    macro = metrics['macro_avg']
    print(f"{'Macro Avg':<15} {macro['precision']:>9.1%} {macro['recall']:>9.1%} "
          f"{macro['f1']:>9.1%} {'':<10}")
    
    # Print micro average (overall)
    micro = metrics['micro_avg']
    print(f"{'Micro Avg':<15} {micro['precision']:>9.1%} {micro['recall']:>9.1%} "
          f"{micro['f1']:>9.1%} {int(micro['support']):>10}")
    
    print("="*80)
    print()
    
    # Print detailed overall metrics
    print("OVERALL METRICS (Micro-Average - Exact Match)")
    print("="*80)
    print(f"Precision: {micro['precision']:.1%}")
    print(f"Recall:    {micro['recall']:.1%}")
    print(f"F1 Score:  {micro['f1']:.1%}")
    print(f"Support:   {int(micro['support'])} entity instances")
    print("="*80)
    print()
    
    print("OVERALL METRICS (Macro-Average - Per-Class)")
    print("="*80)
    print(f"Precision: {macro['precision']:.1%}")
    print(f"Recall:    {macro['recall']:.1%}")
    print(f"F1 Score:  {macro['f1']:.1%}")
    print("="*80)
    print()
    
    # Print error count
    print(f"Total error cases: {len(metrics['errors'])}")
    print()


if __name__ == '__main__':
    # Test with sample data
    sample_results = [
        {
            'pred_entities': [('PERSON', 'John'), ('ORG', 'Google')],
            'truth_entities': [('PERSON', 'John'), ('ORG', 'Google'), ('GPE', 'USA')]
        },
        {
            'pred_entities': [('DATE', 'Monday'), ('MONEY', '$100')],
            'truth_entities': [('DATE', 'Monday'), ('MONEY', '$100')]
        },
        {
            'pred_entities': [('ORG', 'Apple'), ('PERSON', 'Tim Cook')],
            'truth_entities': [('ORG', 'Apple Inc.'), ('PERSON', 'Tim Cook')]
        }
    ]
    
    metrics = calculate_ner_metrics_sklearn(sample_results)
    print_ner_metrics(metrics)
