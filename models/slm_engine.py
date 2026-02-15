import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


print("Loading Local TinyLlama SLM...")

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,
    device_map="cpu"
)

model.eval()

print("TinyLlama loaded successfully")


def build_prompt(query):

    prompt = f"""<|system|>
You are a professional banking AI assistant. Answer clearly and accurately.

<|user|>
{query}

<|assistant|>
"""

    return prompt


def generate_response(query):

    prompt = build_prompt(query)

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():

        outputs = model.generate(
            inputs["input_ids"],
            max_new_tokens=120,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "<|assistant|>" in response:
        response = response.split("<|assistant|>")[-1].strip()

    return response
