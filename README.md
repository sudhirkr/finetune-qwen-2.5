# Qwen 2.5 Fine-tuning for Named Entity Recognition (NER)

This repository contains scripts for fine-tuning and running inference with Qwen 2.5 models for Named Entity Recognition tasks, specifically tested on the OntoNotes dataset.

## 📋 Overview

This project demonstrates how to:
- Fine-tune Qwen 2.5 models using LoRA (Low-Rank Adaptation) for efficient training
- Perform NER inference on custom datasets
- Compare fine-tuned model performance vs. few-shot learning
- Evaluate model performance with precision, recall, and F1 metrics

## 🚀 Features

- **Efficient Fine-tuning**: Uses LoRA with PEFT for memory-efficient training
- **Python 3.9 Compatible**: Works with standard transformers and PEFT libraries
- **Gradient Checkpointing**: Enables training on limited GPU memory
- **Multiple Inference Modes**: 
  - Fine-tuned model inference
  - Few-shot learning with base model
- **Comprehensive Evaluation**: Detailed metrics and error analysis
- **OntoNotes Support**: Tested on OntoNotes 5.0 dataset

## 📁 Project Structure

```
finetune-qwen-2.5/
├── finetune_ner.py                    # Fine-tuning script
├── inference_onto_notes.py            # Inference with fine-tuned model
├── inference_onto_notes_fewshot.py    # Few-shot inference with base model
├── utils/                             # Utility scripts
│   ├── analyze_errors.py              # Error analysis and categorization
│   ├── boundary_postprocessor.py      # Entity boundary correction
│   ├── compare_postprocessing.py      # Post-processing comparison tools
│   └── ner_metrics_sklearn.py         # Metrics calculation using sklearn
├── data/                              # Dataset directory
│   └── generated_ner_dataset.jsonl    # Training data (not included)
├── models/                            # Saved models (created during training)
├── checkpoints/                       # Training checkpoints (created during training)
└── README.md                          # This file
```

## 🔧 Utility Scripts

The `utils/` directory contains helper scripts for error analysis and model improvement:

### 1. **analyze_errors.py** - Error Analysis Tool
Categorizes and analyzes NER prediction errors to identify patterns and improvement opportunities.

**Features:**
- Categorizes errors into types: missing entities, extra predictions, type confusion, boundary errors
- Generates detailed statistics and reports
- Provides training data suggestions based on error patterns
- Identifies problematic entity types and values

**Usage:**
```bash
python utils/analyze_errors.py
```

**Input:** Expects `eval_errors_fast.json` file with error cases  
**Output:** Comprehensive error analysis report with statistics and suggestions

### 2. **boundary_postprocessor.py** - Entity Boundary Correction
Post-processes NER predictions to fix common boundary detection issues without retraining.

**Features:**
- Fixes missing trailing punctuation (e.g., `--`, `'`, `.`, `;`)
- Corrects possessive markers (`'s`, `s'`)
- Removes extra leading articles (`the`, `a`, `an`)
- Removes extra leading prepositions (`over`, `about`, `around`, `since`)
- Handles compound entities (e.g., `non-U.S.`)
- Normalizes numeric entity types

**Usage:**
```python
from utils.boundary_postprocessor import BoundaryPostProcessor

processor = BoundaryPostProcessor()
fixed_entities = processor.process_entities(entities, original_text)
```

**Impact:** Can improve F1 score by ~3-5% by fixing boundary errors (which account for ~32% of errors)

### 3. **ner_metrics_sklearn.py** - Advanced Metrics Calculation
Calculates detailed NER metrics using scikit-learn's classification report.

**Features:**
- Per-entity-type precision, recall, and F1 scores
- Micro-average (overall) and macro-average (per-class) metrics
- Detailed error tracking
- Pretty-printed reports

**Usage:**
```python
from utils.ner_metrics_sklearn import calculate_ner_metrics_sklearn, print_ner_metrics

metrics = calculate_ner_metrics_sklearn(eval_results, subset)
print_ner_metrics(metrics)
```

**Output:**
- Classification report with per-entity metrics
- Overall micro and macro averages
- Error case tracking

### 4. **compare_postprocessing.py** - Post-processing Comparison
Compares model performance before and after applying boundary post-processing.

**Features:**
- Side-by-side comparison of raw vs. post-processed predictions
- Quantifies improvement from post-processing
- Identifies which corrections are most effective

**Usage:**
```bash
python utils/compare_postprocessing.py
```

## 🛠️ Installation


### Prerequisites

- Python 3.9+
- CUDA-compatible GPU (recommended: 16GB+ VRAM)
- PyTorch with CUDA support

### Install Dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers peft datasets trl accelerate bitsandbytes
pip install pandas numpy scikit-learn
```

## 📊 Dataset Format

The training data should be in JSONL format with the following structure:

```json
{
  "input": "Your text here...",
  "expected_output": [
    {"entity_name": "PERSON", "entity_value": "John Doe"},
    {"entity_name": "ORG", "entity_value": "Google"}
  ]
}
```

Place your dataset at `./data/generated_ner_dataset.jsonl`.

## 🎯 Usage

### 1. Fine-tuning

Train the model on your NER dataset:

```bash
python finetune_ner.py
```

**Key Configuration:**
- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- LoRA rank: 64
- Training epochs: 5
- Batch size: 2 (with gradient accumulation of 8)
- Learning rate: 5e-5

**Output:**
- Trained model saved to `./models/finetuned-gemma-3/`
- Training logs in `training_results.log`
- Checkpoints in `./checkpoints/`

### 2. Inference with Fine-tuned Model

Run inference on test data:

```bash
python inference_onto_notes.py
```

**Features:**
- Loads fine-tuned model with LoRA adapters
- Evaluates on OntoNotes test set
- Generates detailed metrics and error analysis
- Saves results to CSV files

### 3. Few-shot Inference (No Fine-tuning)

Compare with base model using few-shot learning:

```bash
python inference_onto_notes_fewshot.py
```

**Features:**
- Uses base Qwen 2.5 model without fine-tuning
- Includes 3 example demonstrations in prompt
- Useful for baseline comparison

## 📈 Model Configuration

### LoRA Configuration

```python
lora_config = LoraConfig(
    r=64,                    # LoRA rank
    lora_alpha=128,          # LoRA alpha
    target_modules=[         # Modules to apply LoRA
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
)
```

### Training Arguments

```python
TrainingArguments(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=5,
    learning_rate=5e-5,
    bf16=True,
    gradient_checkpointing=True,
    save_strategy="epoch",
    eval_strategy="epoch",
)
```

## 🎓 Supported Entity Types

The model is trained to recognize various entity types including:
- **PERSON**: People names
- **ORG**: Organizations
- **GPE**: Geopolitical entities
- **DATE**: Dates and time expressions
- **CARDINAL**: Numerical values
- **MONEY**: Monetary values
- **PERCENT**: Percentages
- And more...

## 📊 Evaluation Metrics

The inference scripts provide:
- **Precision**: Accuracy of predicted entities
- **Recall**: Coverage of actual entities
- **F1 Score**: Harmonic mean of precision and recall
- **Exact Match Accuracy**: Percentage of perfect predictions
- **Error Analysis**: Detailed breakdown of prediction errors

## 🔧 Troubleshooting

### Out of Memory (OOM) Errors

1. Reduce batch size in training arguments
2. Increase gradient accumulation steps
3. Enable gradient checkpointing (already enabled)
4. Use smaller model variant

### CUDA Errors

```bash
# Force single GPU usage
export CUDA_VISIBLE_DEVICES=0
```

### Slow Training

1. Increase `dataloader_num_workers` (currently 4)
2. Use mixed precision training (bf16 already enabled)
3. Reduce evaluation frequency

## 📝 License

This project is provided as-is for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📧 Contact

For questions or issues, please open an issue on GitHub.

## 🙏 Acknowledgments

- [Qwen Team](https://github.com/QwenLM/Qwen) for the base models
- [Hugging Face](https://huggingface.co/) for transformers and PEFT libraries
- OntoNotes dataset creators

## 📚 References

- [Qwen 2.5 Model Card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [PEFT Documentation](https://huggingface.co/docs/peft)

---

**Note**: This project uses Qwen 2.5 0.5B model by default. You can switch to larger models (1.5B, 3B, 7B) by modifying the `model_name` variable in the scripts, but ensure you have sufficient GPU memory.
