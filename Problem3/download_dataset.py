from datasets import load_dataset

dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

for split in ["train", "validation", "test"]:
    text = "\n".join(dataset[split]["text"])

    with open(f"{split}.txt", "w", encoding="utf-8") as f:
        f.write(text)
