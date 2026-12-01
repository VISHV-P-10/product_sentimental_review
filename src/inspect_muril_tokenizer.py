
from transformers import AutoTokenizer

MODEL_NAME = "google/muril-base-cased"

print("Loading MuRIL tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\nTokenizer loaded successfully!")

print("Vocabulary size:", tokenizer.vocab_size)
print("Maximum model length:", tokenizer.model_max_length)

examples = [
    "Yaar this movie bahut achi hai 😍",
    "Mujhe ye movie bilkul pasand nahi",
    "Bhai kya bakwas movie hai",
    "Aaj ka din bahut accha tha",
    "I am feeling very happy today"
]

for text in examples:

    print("\n" + "=" * 60)
    print("Original text:", text)

    tokens = tokenizer.tokenize(text)

    print("Tokens:", tokens)
    print("Number of tokens:", len(tokens))

    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    print("Input IDs shape:", encoded["input_ids"].shape)
    print("Attention mask shape:", encoded["attention_mask"].shape)

    print("Decoded text:",
          tokenizer.decode(
              encoded["input_ids"][0],
              skip_special_tokens=True
          ))

print("\nTokenizer exploration completed!")
