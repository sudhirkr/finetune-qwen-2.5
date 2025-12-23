# -*- coding: utf-8 -*-
"""
Qwen-2.5 Few-Shot NER Inference for OntoNotes
Uses base model with few-shot examples (no fine-tuning)
"""

import os
import torch
import json
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import re

# --- Configuration ---
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_SEQ_LENGTH = 4096
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 1. Load Base Model (No Fine-tuning) ---
print(f"Loading base model: {BASE_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
print("Base model loaded successfully.")
model.eval()

# --- 2. Few-Shot Examples ---
FEW_SHOT_EXAMPLES = """Here are some examples:

Example 1:
Text: "Kao officials previously have said they are interested in selling detergents in the U.S. , but so far the company has focused on acquisitions , such as last year 's purchase of Andrew Jergens Co. , a Cincinnati hand - lotion maker ."
Entities: [{"entity_name": "ORG", "entity_value": "Kao"}, {"entity_name": "GPE", "entity_value": "U.S."}, {"entity_name": "DATE", "entity_value": "last year 's"}, {"entity_name": "ORG", "entity_value": "Andrew Jergens Co."}, {"entity_name": "GPE", "entity_value": "Cincinnati"}]


Example 2:
Text: "The meeting is scheduled for October 15, 2024 at 3:00 PM."
Entities: [{"entity_name": "DATE", "entity_value": "October 15, 2024"}, {"entity_name": "TIME", "entity_value": "3:00 PM"}]

Example 3:
Text: "The interest - only securities were priced at 35 1/2 to yield 10.72 % ."
Entities: [{"entity_name": "CARDINAL", "entity_value": "35 1/2"}, {"entity_name": "PERCENT", "entity_value": "10.72 %"}]
"""

# --- 3. Helper Functions ---
def create_fewshot_prompt(text, tokenizer):
    """Create a few-shot prompt for NER."""
    system_prompt = (
        "You are an expert NER assistant. Identify and extract all entities from the text: "
        "PERSON (people), NORP (nationalities/religions/politics), FAC (buildings/airports), "
        "ORG (companies/agencies), GPE (countries/cities), LOC (locations), PRODUCT (objects), "
        "EVENT (named events), WORK_OF_ART (titles), LAW (legal documents), LANGUAGE (languages), "
        "DATE, TIME, PERCENT, MONEY, QUANTITY, ORDINAL, and CARDINAL.\n\n"
        f"{FEW_SHOT_EXAMPLES}\n\n"
        "Now extract entities from the following text. "
        "Output ONLY a JSON list of objects with 'entity_name' and 'entity_value' keys. "
        "If no entities are found, output an empty list []."
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Text: \"{text}\"\nEntities:"}
    ]
    
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    return prompt_text

def parse_json_garbage(s):
    """Attempt to extract JSON list or objects from a string."""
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
        
    label_keys = ["entity_name", "Name", "type", "label", "category", "entity_type", "name"]
    value_keys = ["entity_value", "Value", "value", "entity", "text", "content"]
    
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
    
    if not label:
        label = e.get("entity_name") or e.get("Name") or e.get("type") or e.get("label") or ""
        
    value = ""
    for k in value_keys:
        val = e.get(k)
        if val and str(val).upper().strip() != label:
            value = str(val).strip()
            break
            
    label_str = str(label).upper().strip()
    value_str = str(value).strip()
    
    if label_str not in valid_categories and value_str.upper() in valid_categories:
        label_str, value_str = value_str, label_str
        
    return label_str, value_str

def run_inference(examples, model, tokenizer, device, title="Inference", quiet=False):
    """Run few-shot inference on examples."""
    if not quiet:
        print(f"\n{'='*20} {title} {'='*20}")
    
    results = []
    
    for i, example in enumerate(examples):
        if not quiet:
            print(f"\nExample {i+1}")
            print("Input:", example.get("input", "N/A"))

        prompt_text = create_fewshot_prompt(example.get("input", ""), tokenizer)
        print("Prompt Text:", prompt_text)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False, 
                pad_token_id=tokenizer.eos_token_id,
            )
        
        generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)

        if not quiet:
            print("Generated Output:", generated_text)
            print("\nExpected Output:", example.get("expected_output", "N/A"))
            print("-" * 40)

        pred_json = parse_json_garbage(generated_text)
        
        p_entities = []
        def extract_items(data):
            nonlocal p_entities
            if isinstance(data, dict):
                if "entities" in data and isinstance(data["entities"], list):
                    p_entities.extend(data["entities"])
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

# --- 4. Main Evaluation ---
def main():
    print(f"\n{'='*20} Few-Shot NER Evaluation {'='*20}")
    
    test_data_path = "data/ontonotes_test.jsonl"
    eval_size = 50
    
    if os.path.exists(test_data_path):
        print(f"Running few-shot evaluation on {eval_size} examples...")
        val_dataset = load_dataset("json", data_files=test_data_path, split="train")
        subset = [val_dataset[i] for i in range(min(eval_size, len(val_dataset)))]
        
        eval_results = run_inference(subset, model, tokenizer, DEVICE, quiet=False)
        
        # Metrics Counters
        categories = [
            "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT",
            "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE",
            "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"
        ]
        stats_ner = {cat: {"TP": 0, "FP": 0, "FN": 0} for cat in categories}
        errors = []
        
        for i, res in enumerate(eval_results):
            has_error = False
            preds_ner = set(res["pred_entities"])
            truth_ner = set(res["truth_entities"])
            print("preds_ner", preds_ner)
            print("truth_ner", truth_ner)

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
        print("\n--- NER Metrics (Few-Shot) ---")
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
        
        # Save errors
        if errors:
            with open("eval_errors_fewshot.json", "w") as f:
                json.dump(errors, f, indent=4)
            print(f"\nSaved {len(errors)} error cases to eval_errors_fewshot.json")
    else:
        print("No test data found.")

if __name__ == "__main__":
    main()
