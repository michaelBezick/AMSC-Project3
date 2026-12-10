import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np

import time
import json
import platform
import subprocess
import os
import matplotlib.pyplot as plt

with open("./train.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
print("".join(chars))
print(vocab_size)

# create mapping
ctoi = {c: i for i, c in enumerate(chars)}
itoc = {i: c for i, c in enumerate(chars)}
encode = lambda s: [ctoi[c] for c in s]
decode = lambda s: [itoc[i] for i in s]

# test mapping
s = "hi there"
print(s)
print(encode(s))
print(decode(encode(s)))

# encode entire text
data = torch.tensor(encode(text), dtype=torch.long)
print(data.shape)

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

block_size = 256  # context length
batch_size = 16
max_iters = 20_000
eval_interval = 500
learning_rate = 1e-3
device = torch.device("mps")
eval_iters = 50
n_embed = 128
n_head = 4
n_layer = 4


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    x = x.to(device)
    y = y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()

    model.train()

    return out


xb, yb = get_batch("train")
print("inputs")
print(xb)
print("targets")
print(yb)


class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(
            *[Block(n_embed, n_head=n_head) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embed)

        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_embed = self.token_embedding_table(idx)
        pos_embed = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_embed + pos_embed
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(-1)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


class Block(nn.Module):
    def __init__(self, n_embed, n_head):
        super().__init__()
        head_size = n_embed // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class FeedForward(nn.Module):

    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, n_embed),
            nn.ReLU(),
            nn.Linear(n_embed, n_embed),
        )

    def forward(self, x):
        return self.net(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embed)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        v = self.value(x)
        out = wei @ v
        return out

model = LanguageModel().to(device)

# Load previously trained model
model.load_state_dict(
    torch.load("model_state_dict.pt", map_location=device)
)
model.eval()

# Recover previously saved losses
train_losses = np.load("train_losses.npy")
val_losses = np.load("val_losses.npy")
eval_steps = np.load("eval_steps.npy")

num_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

# Recover training time from terminal output
training_time = 564.81

# No explicit seed was set during training
seed = None

print(f"Number of parameters: {num_params:,}")
print(f"Training time: {training_time / 60:.2f} minutes")
print(f"Final training loss: {train_losses[-1]:.4f}")
print(f"Final validation loss: {val_losses[-1]:.4f}")

metadata = {
    "dataset": {
        "name": "WikiText-2 raw",
        "file": "train.txt",
        "file_size_bytes": os.path.getsize("train.txt"),
        "total_characters": len(text),
        "vocab_size": vocab_size,
        "training_characters": len(train_data),
        "validation_characters": len(val_data),
        "tokenization": "character-level",
        "train_fraction": 0.9,
        "validation_fraction": 0.1,
    },
    "hyperparameters": {
        "block_size": block_size,
        "batch_size": batch_size,
        "max_iters": max_iters,
        "eval_interval": eval_interval,
        "eval_iters": eval_iters,
        "learning_rate": learning_rate,
        "n_embed": n_embed,
        "n_head": n_head,
        "n_layer": n_layer,
        "feedforward_dim": model.blocks[0].ffwd.net[0].out_features,
        "optimizer": "Adam",
    },
    "model": {"num_parameters": num_params},
    "hardware": {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "device": str(device),
        "pytorch_version": str(torch.__version__),
    },
    "training": {
        "training_time_seconds": training_time,
        "training_time_minutes": training_time / 60,
        "tokens_processed": max_iters * batch_size * block_size,
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
    },
}

with open("experiment_info.json", "w") as f:
    json.dump(metadata, f, indent=4)

plt.figure(figsize=(8, 5))

plt.plot(eval_steps, train_losses, label="Training")
plt.plot(eval_steps, val_losses, label="Validation")

plt.xlabel("Training iteration")
plt.ylabel("Cross-entropy loss")
plt.title("Transformer Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("loss_curves.pdf", bbox_inches="tight")
plt.close()

model.eval()

with torch.no_grad():
    context = torch.zeros((1, 1), dtype=torch.long, device=device)

    generated = model.generate(context, max_new_tokens=1000)

    result = "".join(decode(generated[0].tolist()))

print(result)

with open("generated_text.txt", "w", encoding="utf-8") as f:
    f.write(result)
