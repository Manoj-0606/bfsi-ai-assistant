import json
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer
)
import torch

# Load dataset
with open("data/bfsi_alpaca_dataset_200.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Convert to text format
texts = []

for item in data:
    prompt = f"User: {item['instruction']}\nAssistant: {item['output']}"
    texts.append({"text": prompt})

dataset = Dataset.from_list(texts)

# Load TinyLlama
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Tokenize
def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=256
    )

dataset = dataset.map(tokenize)

# Training args
training_args = TrainingArguments(
    output_dir="models/fine_tuned_tinyllama",
    per_device_train_batch_size=2,
    num_train_epochs=3,
    save_steps=500,
    logging_steps=100,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()

# Save model
model.save_pretrained("models/fine_tuned_tinyllama")
tokenizer.save_pretrained("models/fine_tuned_tinyllama")

print("Fine-tuning complete")
