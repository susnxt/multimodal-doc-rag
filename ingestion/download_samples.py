import os
from datasets import load_dataset

os.makedirs("data/raw_docs", exist_ok=True)

print("Downloading 25 real scanned industry documents...")
dataset = load_dataset("nielsr/docvqa_1200_examples", split="train", streaming=True)

for idx, item in enumerate(dataset.take(25)):
    img = item["image"].convert("RGB")
    doc_id = item.get("id", f"doc_{idx}")
    file_path = f"data/raw_docs/sample_{idx:02d}_{doc_id}.png"
    img.save(file_path)

print("Done! Saved 25 scanned document images into data/raw_docs/")