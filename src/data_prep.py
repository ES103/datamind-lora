"""
📊 DataMind-LoRA: NL2SQL Data Engineering Pipeline
Converts raw Text-to-SQL datasets into an Instruction-Response format suitable for SFTTrainer.
"""

import os
import sys
import io
import json
from datasets import load_dataset
from tqdm import tqdm

# Force UTF-8 output on Windows to prevent Emoji crashes
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# --- 1. Configuration ---
DATASET_NAME = "b-mc2/sql-create-context" # High quality Schema + Question -> SQL dataset
OUTPUT_DIR = "data"
TRAIN_FILE = os.path.join(OUTPUT_DIR, "train.jsonl")
TEST_FILE = os.path.join(OUTPUT_DIR, "test.jsonl")
TEST_SPLIT_RATIO = 0.05 # Reserve 5% for the evaluation sandbox

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 2. Prompt Formatting ---
# This is the exact prompt format the model will be trained on and evaluated against.
SYSTEM_PROMPT = "You are an expert database engineer. Given the database schema, write a valid SQL query to answer the user's question. Return ONLY the raw SQL query."

def format_instruction(schema: str, question: str) -> str:
    """Formats the input schema and question into a unified prompt string."""
    return f"""<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nDatabase Schema:\n```sql\n{schema}\n```\n\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n"""

def format_interaction(schema: str, question: str, sql: str) -> dict:
    """
    Creates a full instructional record. 
    'prompt' is what the model sees.
    'completion' is what the model learns to generate.
    Using ChatML format tags commonly supported by Qwen/Llama tokenizers.
    """
    prompt = format_instruction(schema, question)
    
    # We strip trailing spaces/newlines from SQL to ensure clean generation
    completion = f"{sql.strip()}<|im_end|>"
    
    return {
        "text": f"{prompt}{completion}", # Full text for SFTTrainer
        "prompt": prompt,                # Just the prompt (useful for inference testing later)
        "completion": completion         # Just the target SQL
    }

# --- 3. Pipeline Execution ---
def process_data():
    print(f"📥 Downloading dataset: {DATASET_NAME}")
    # This dataset has ~78k rows. We'll use a 5000 row subset for fast local fine-tuning demonstration.
    try:
        dataset = load_dataset(DATASET_NAME, split="train")
        # Shuffle with a fixed seed for reproducibility, take top 5000
        dataset = dataset.shuffle(seed=42).select(range(5000))
    except Exception as e:
         print(f"❌ Failed to load dataset from Hugging Face: {e}")
         return

    print("⚙️ Formatting into Instruction/Response templates...")
    processed_data = []
    
    for row in tqdm(dataset):
        # sql-create-context dataset columns: 'context' (Schema DDL), 'question', 'answer' (SQL)
        schema = row.get("context", "")
        question = row.get("question", "")
        sql = row.get("answer", "")
        
        if not schema or not question or not sql:
            continue
            
        formatted_row = format_interaction(schema, question, sql)
        # Store original data for the Evaluation Sandbox later
        formatted_row["schema"] = schema
        formatted_row["question"] = question
        formatted_row["expected_sql"] = sql
        
        processed_data.append(formatted_row)

    # Split into train/test
    test_size = int(len(processed_data) * TEST_SPLIT_RATIO)
    train_data = processed_data[:-test_size]
    test_data = processed_data[-test_size:]
    
    # Write JSONL
    print(f"💾 Saving {len(train_data)} training records to {TRAIN_FILE}")
    with open(TRAIN_FILE, "w", encoding="utf-8") as f:
        for row in train_data:
            f.write(json.dumps(row) + "\n")
            
    print(f"💾 Saving {len(test_data)} test records to {TEST_FILE}")
    with open(TEST_FILE, "w", encoding="utf-8") as f:
        for row in test_data:
            f.write(json.dumps(row) + "\n")
            
    print("✅ Data Engineering Phase Complete!")

if __name__ == "__main__":
    process_data()
