# -*- coding: utf-8 -*-
"""
Qwen-2.5 NER Inference and Validation Script
Specific for Qwen models and standard PEFT (Python 3.9 compatible)
"""

import os
import torch
import random
import json
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
from peft import PeftModel
from datasets import load_dataset
from tqdm import tqdm
import re

# --- Configuration ---
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Note: The training script saved to models/finetuned-qwen-2.5 even though it used Qwen
MODEL_PATH = "models/finetuned-qwen-2.5" 
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_SEQ_LENGTH = 2048
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 1. Load Model and Tokenizer ---
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Fine-tuned adapter directory not found at: {MODEL_PATH}")

print(f"Loading base model: {BASE_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print(f"Loading fine-tuned adapters from: {MODEL_PATH}")
# Load base model first
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
# Load adapters
model = PeftModel.from_pretrained(base_model, MODEL_PATH)
print("Fine-tuned model loaded successfully.")

model.eval()
# Removed model.to(DEVICE) because device_map="auto" handles placement.
# Forcing .to(DEVICE) on a multi-GPU distributed model causes errors.

# --- 2. Helper Functions ---
def item_to_prompt(item, tokenizer):
    """Convert training-style item to Qwen ChatML prompt with consistent expert instruction."""
    # Use the OntoNotes entity types to match the test data
    system_prompt = (
        "You are an expert NER assistant. Identify and extract all entities from the text: "
        "PERSON (people), NORP (nationalities/religions/politics), FAC (buildings/airports), "
        "ORG (companies/agencies), GPE (countries/cities), LOC (locations), PRODUCT (objects), "
        "EVENT (named events), WORK_OF_ART (titles), LAW (legal documents), LANGUAGE (languages), "
        "DATE, TIME, PERCENT, MONEY, QUANTITY, ORDINAL, and CARDINAL. "
        "Output ONLY a JSON list of objects with 'entity_name' and 'entity_value' keys. "
        "If no entities are found, output an empty list []."
    )
    # The dataset uses 'task' or 'instruction' or 'input'
    # Training script used 'input' for the user message
    user_input = item.get("input") or item.get("text") or ""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    return text

def parse_json_garbage(s):
    """Attempt to extract JSON list or objects from a string that might have extra tokens"""
    try:
        # 1. Try to find a list [ ... ]
        start = s.find('[')
        end = s.rfind(']') + 1
        if start != -1 and end != 0:
            return json.loads(s[start:end])
        
        # 2. Try to find individual objects { ... } and wrap in list
        objs = re.findall(r'\{[^{}]*\}', s)
        if objs:
            return [json.loads(o) for o in objs]
    except Exception:
        pass
    return []

def normalize_entity(e):
    """Normalize entity dictionary keys and values for comparison."""
    if not isinstance(e, dict):
        return "", ""
        
    # Potential keys for labels and values
    label_keys = ["entity_name", "Name", "type", "label", "category", "entity_type", "name"]
    value_keys = ["entity_value", "Value", "value", "entity", "text", "content", "name"]
    
    # OntoNotes entity categories
    valid_categories = [
        "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", 
        "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE", 
        "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"
    ]
    
    label = ""
    for k in label_keys:
        val = e.get(k)
        if val and str(val).upper().strip() in valid_categories:
            label = str(val).upper().strip()
            break
    
    # If no valid category found in label keys, just take the first one that looks like a label
    if not label:
        label = e.get("entity_name") or e.get("Name") or e.get("type") or e.get("label") or ""
        
    value = ""
    for k in value_keys:
        val = e.get(k)
        if val and str(val).upper().strip() != label:
            value = str(val).strip()
            break
            
    # Final cleanup and swap if necessary
    label_str = str(label).upper().strip()
    value_str = str(value).strip()
    
    if label_str not in valid_categories and value_str.upper() in valid_categories:
        label_str, value_str = value_str, label_str
        
    return label_str, value_str

def run_inference(examples, model, tokenizer, device, title="Inference", quiet=False):
    """Run inference on a list of examples and return predictions/ground_truth."""
    if not quiet:
        print(f"\n{'='*20} {title} {'='*20}")
    
    results = []
    
    for i, example in enumerate(examples):
        if not quiet:
            print(f"\nExample {i+1}")
            print("Task:", example.get("task", "N/A"))
            print("Input:", example.get("input", "N/A"))

        prompt_text = item_to_prompt(example, tokenizer)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1048,
                do_sample=False, 
                pad_token_id=tokenizer.eos_token_id,
            )
        
        generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)

        if not quiet:
            print("Generated Output:", generated_text)
            print("\n")
            print("Expected Output :", example.get("expected_output", "N/A"))
            print("-" * 40)

        pred_json = parse_json_garbage(generated_text)
        
        p_entities = []
        # Robust extraction from nested or list formats
        def extract_items(data):
            nonlocal p_entities
            if isinstance(data, dict):
                if "entities" in data and isinstance(data["entities"], list):
                    p_entities.extend(data["entities"])
                
                # If it's just a flat entity object
                elif any(k in data for k in ["type", "entity_name", "label"]):
                    p_entities.append(data)
            elif isinstance(data, list):
                for item in data:
                    extract_items(item)
        
        extract_items(pred_json)

        truth_json = example.get("expected_output", {})
        t_entities = []
        
        if isinstance(truth_json, dict):
            t_entities = truth_json.get("entities", [])
        elif isinstance(truth_json, list):
            t_entities = truth_json
            
        if not quiet:
            print("DEBUG - Raw pred_entities:", p_entities)
            print("DEBUG - Raw truth_entities:", t_entities)
            
        pred_normalized = [normalize_entity(e) for e in p_entities if normalize_entity(e)[0]]
        truth_normalized = [normalize_entity(e) for e in t_entities if normalize_entity(e)[0]]
        
        if not quiet:
            print("DEBUG - Normalized pred_entities:", pred_normalized)
            print("DEBUG - Normalized truth_entities:", truth_normalized)
            
        results.append({
            "pred_entities": pred_normalized,
            "truth_entities": truth_normalized,
        })
        
    return results

# --- 3. Main Validation Workflow ---

def main():
    # A. Load Validation Dataset from Disk
    test_data_path = "data/ontonotes_test.jsonl"
    # if os.path.exists(test_data_path):
    #     print(f"Loading validation dataset from {test_data_path}...")
    #     try:
    #         val_dataset = load_dataset(
    #             "json",
    #             data_files=test_data_path,
    #             split="train"
    #         )
            
    #         # Test the first 5 examples from the file (not random)
    #         num_to_test = min(5, len(val_dataset))
    #         examples_from_file = [val_dataset[i] for i in range(num_to_test)]
    #         run_inference(examples_from_file, model, tokenizer, DEVICE, title=f"Testing the First {num_to_test} Examples from Dataset")
    #     except Exception as e:
    #         print(f"Error processing dataset: {e}")
    # else:
    #     print(f"Validation file {test_data_path} not found. Skipping file-based test.")

    # # B. Run specific Edge Case Examples
    # edge_case_examples = [
    #     {
    #         "task": "Identify and extract all entities such as names, organizations, emails, nationalities, and URLs from the given text.",
    #         "input": "Maria Esteban, a Spanish researcher, reached out via maria.esteban98@csci.es regarding the new proposal.",
    #         "expected_output": [
    #             {"entity_name": "NAME", "entity_value": "Maria Esteban"},
    #             {"entity_name": "NATIONALITY", "entity_value": "Spanish"},
    #             {"entity_name": "EMAIL", "entity_value": "maria.esteban98@csci.es"}
    #         ]
    #     },
    #     {
    #         "task": "Identify and extract all entities such as names, organizations, emails, nationalities, and URLs from the given text.",
    #         "input": "The latest build was pushed by Ethan Cole from RapidPixel Labs. More info: https://rapidpixel.dev/update",
    #         "expected_output": [
    #             {"entity_name": "NAME", "entity_value": "Ethan Cole"},
    #             {"entity_name": "ORGANIZATION", "entity_value": "RapidPixel Labs"},
    #             {"entity_name": "URL", "entity_value": "https://rapidpixel.dev/update"}
    #         ]
    #     }
    # ]
    # run_inference(edge_case_examples, model, tokenizer, DEVICE, title="Specific Edge Cases")

    # C. Automated Metric Calculation
    print(f"\n{'='*20} Automated Performance Metrics {'='*20}")
    eval_size = 5 # Fixed to 5 examples as requested
    if os.path.exists(test_data_path):
        print(f"Running automated evaluation on {eval_size} examples...")
        val_dataset = load_dataset("json", data_files=test_data_path, split="train")
        subset = [val_dataset[i] for i in range(min(eval_size, len(val_dataset)))]
        print("subset",subset)
        
        eval_results = run_inference(subset, model, tokenizer, DEVICE, quiet=False)
        
        # Metrics Counters - OntoNotes entity types
        categories = [
            "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT",
            "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE",
            "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"
        ]
        stats_ner = {cat: {"TP": 0, "FP": 0, "FN": 0} for cat in categories}
        errors = []
        
        for i, res in enumerate(eval_results):
            has_error = False
            # 1. NER Metrics
            preds_ner = set(res["pred_entities"])
            truth_ner = set(res["truth_entities"])
            print("preds_ner",preds_ner)
            print("truth_ner",truth_ner)

            for cat in categories:
                cat_preds = {val for name, val in preds_ner if name == cat}
                cat_truth = {val for name, val in truth_ner if name == cat}
                tp_count = len(cat_preds & cat_truth)
                fp_count = len(cat_preds - cat_truth)
                fn_count = len(cat_truth - cat_preds)
                stats_ner[cat]["TP"] += tp_count
                stats_ner[cat]["FP"] += fp_count
                stats_ner[cat]["FN"] += fn_count
                if fp_count > 0 or fn_count > 0:
                    has_error = True

            if has_error:
                errors.append({
                    "index": i,
                    "prediction": res,
                    "ground_truth": subset[i]
                })

        # Display Results
        print("\n--- NER Metrics ---")
        metric_rows = []
        for cat, s in stats_ner.items():
            tp, fp, fn = s["TP"], s["FP"], s["FN"]
            if tp + fp + fn == 0: continue
            prec = tp / (tp + fp + 1e-9)
            rec  = tp / (tp + fn + 1e-9)
            f1   = 2 * prec * rec / (prec + rec + 1e-9)
            metric_rows.append({"Entity": cat, "F1": f"{f1:.1%}", "TP": tp, "FP": fp, "FN": fn})
        if metric_rows:
            print(pd.DataFrame(metric_rows))
        else:
            print("No entities found for evaluation.")
        
        # Save errors for analysis
        if errors:
            with open("eval_errors.json", "w") as f:
                json.dump(errors, f, indent=4)
            print(f"\nSaved {len(errors)} error cases to eval_errors.json for analysis.")
    else:
        print("No test data found for automated evaluation.")

if __name__ == "__main__":
    main()
