
import torch

from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "google/muril-base-cased"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading pretrained MuRIL encoder...")
model = AutoModel.from_pretrained(MODEL_NAME)

# Use evaluation mode
model.eval()

print("\nModel loaded successfully!")

print("Model architecture:")
print(model.config)

# Example Hinglish tweet
text = "Yaar this movie bahut achi hai, I loved it 😍"

# Convert text into tensors
inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=128
)

print("\nInput text:", text)
print("Input IDs:", inputs["input_ids"])
print("Attention mask:", inputs["attention_mask"])

# Run a forward pass without calculating gradients
with torch.no_grad():

    outputs = model(**inputs)

# Extract contextual representations
hidden_states = outputs.last_hidden_state

print("\nOutput shape:", hidden_states.shape)

# Extract the representation of the first token ([CLS])
cls_embedding = hidden_states[:, 0, :]

print("CLS embedding shape:", cls_embedding.shape)

print("\nMuRIL smoke test completed successfully!")
