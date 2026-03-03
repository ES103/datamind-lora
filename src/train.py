"""
🤖 DataMind-LoRA: QLoRA Fine-Tuning Pipeline
Uses Hugging Face SFTTrainer to fine-tune a small base model (Qwen2.5-0.5B-Instruct) on NL2SQL data.
Loads the model in 4-bit quantization and injects LoRA adapters to freeze main weights and save memory.
"""

import os
import sys
import io
import torch

# Force UTF-8 output on Windows to prevent Emoji crashes
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# --- 1. Configuration ---
# To prevent OOM and train fast, we use a 0.5B model. The logic here supports 70B models identically.
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct" 
DATASET_PATH = "data/train.jsonl"
OUTPUT_DIR = "out/models/datamind-lora-qwen"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def train():
    print(f"🚀 Initializing QLoRA Training for {MODEL_NAME}")
    
    # --- 2. Load Dataset ---
    print("📖 Loading processed training data...")
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
    
    # --- 3. Tokenizer Setup ---
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token # Standard practice for causal LM
    tokenizer.padding_side = "right"          # Fixes issues with SFTTrainer
    
    # --- 4. Model Quantization Config (bitsandbytes) ---
    # Load the massive base model parameters in 4-bit NormalFloat precision.
    # This acts as our frozen "Brain".
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16 # Compute activations in FP16 for speed
    )
    
    print("🧠 Loading 4-bit Base Model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model.config.use_cache = False # Required for gradient checkpointing
    
    # Prepare model for PEFT (fixes LayerNorm issues in 4-bit)
    model = prepare_model_for_kbit_training(model)
    
    # --- 5. LoRA Configuration (The "Adapter") ---
    # We only train these tiny bypassed matrices instead of the whole model (1.5% of params)
    peft_config = LoraConfig(
        r=16,               # Rank of the factorization (determines parameter count)
        lora_alpha=32,      # Scaling factor
        lora_dropout=0.05,  # Regularization
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"] # Target attention layers
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    # --- 6. Training Arguments ---
    from trl import SFTConfig
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,        # Micro batch size
        gradient_accumulation_steps=4,        # Effective batch size = 4*4 = 16
        optim="paged_adamw_8bit",             # Memory efficient optimizer
        learning_rate=2e-4,                   # Standard for LoRA
        lr_scheduler_type="cosine",           # Smooth decay
        num_train_epochs=1,                   # 1 Epoch for demonstration (5000 rows)
        logging_steps=10,
        save_strategy="epoch",
        fp16=False,                           # Disable FP16 due to BFloat16 Amp scaling bug
        report_to="none",                     # Disable wandb/tensorboard for local dev
        dataset_text_field="text",
    )
    
    # --- 7. SFTTrainer ---
    print("🎓 Starting SFTTrainer...")
        
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,
        args=training_args,
    )
    
    # --- 8. Execute Training Loop ---
    print("⏳ Training in progress...")
    trainer.train()
    
    # --- 9. Save Adapter ---
    print(f"💾 Saving fine-tuned LoRA adapters to {OUTPUT_DIR}/final")
    trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "final"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final"))
    print("✅ Training Phase Complete!")

if __name__ == "__main__":
    train()
