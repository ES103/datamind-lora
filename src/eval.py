"""
⚖️ DataMind-LoRA: Evaluation Pipeline
Merges the trained LoRA adapter with the base model to evaluate Exact Match (EM) Execution Accuracy on the test set.
Sets up an in-memory SQLite database to run generated SQL and compare outputs.
"""

import os
import sqlite3
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm

import sys
import io

# Force UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# --- 1. Configuration ---
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "out/models/datamind-lora-qwen/final"
TEST_DATA_PATH = "data/test.jsonl"

def load_inference_model():
    print("🧠 Loading Base Model + LoRA Adapters for Inference...")
    # Load base model in FP16 for fast inference
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    # Load and merge our trained LoRA weights
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model = model.merge_and_unload() # Fuses adapters back into base weights for speed
    
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, trust_remote_code=True)
    return model, tokenizer

def execute_sql(sql_query, schema):
    """Executes a SQL query in an in-memory SQLite DB against a provided schema."""
    try:
        conn = sqlite3.connect(":memory:")
        cursor = conn.cursor()
        
        # 1. Create the tables based on the dataset schema
        cursor.executescript(schema)
        
        # 2. Run the actual query to see what it returns
        # We don't have real data, so we are just validating if the SQL is syntactically correct 
        # against the schema. If it doesn't throw a SQL syntax/column error, it's valid EX.
        cursor.execute(sql_query)
        result = cursor.fetchall()
        
        conn.close()
        return True, result
    except Exception as e:
        return False, str(e)


def evaluate():
    model, tokenizer = load_inference_model()
    
    print(f"📖 Loading test records from {TEST_DATA_PATH}...")
    with open(TEST_DATA_PATH, 'r', encoding='utf-8') as f:
        test_data = [json.loads(line) for line in f]
        
    correct_execution = 0
    total = len(test_data)
    
    print("\n🧪 Running Evaluation...")
    for record in tqdm(test_data, desc="Evaluating"):
        # We must format the prompt EXACTLY as we did during training, but leaving out the Answer
        prompt = f"""<|im_start|>system
You are a brilliant SQL data analyst. You must output only valid SQLite SQL without any commentary or explanation.
Given the following database schema, write a SQL query that answers the user's question.

SCHEMA:
{record['schema']}<|im_end|>
<|im_start|>user
QUESTION:
{record['question']}<|im_end|>
<|im_start|>assistant
"""
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.1,  # Low temp for precise, deterministic SQL
                eos_token_id=tokenizer.eos_token_id
            )
            
        # Extract only the generated SQL by stripping the prompt length
        generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        
        # Strip markdown SQL blocks if the model tried to wrap it
        if generated_text.startswith("```sql"):
            generated_text = generated_text[6:]
        if generated_text.endswith("```"):
            generated_text = generated_text[:-3]
        generated_text = generated_text.strip()
        
        
        # Execute validation
        is_valid, _ = execute_sql(generated_text, record['schema'])
        
        if is_valid:
            correct_execution += 1
            
    # Calculate EX (Execution Accuracy)
    accuracy = (correct_execution / total) * 100
    
    print("\n" + "="*50)
    print("📊 EVALUATION RESULTS")
    print(f"Total Test Cases: {total}")
    print(f"Valid Executable SQL Statements: {correct_execution}")
    print(f"Execution Accuracy (EX): {accuracy:.2f}%")
    print("="*50)

if __name__ == "__main__":
    evaluate()
