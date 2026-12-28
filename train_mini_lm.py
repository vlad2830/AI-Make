#!/usr/bin/env python3


from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F



BLOCK = 128
BATCH = 32
DIM = 128
HEADS = 4
LAYERS = 4
DROPOUT = 0.1
STEPS = 20000
LR = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Head(nn.Module):
    def __init__(self, head_size: int):
        super().__init__()
        self.key = nn.Linear(DIM, head_size, bias=False)
        self.query = nn.Linear(DIM, head_size, bias=False)
        self.value = nn.Linear(DIM, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK, BLOCK)))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        b, t, c = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
        wei = wei.masked_fill(self.tril[:t, :t] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.drop(wei)
        return wei @ self.value(x)


class MultiHead(nn.Module):
    def __init__(self):
        super().__init__()
        hs = DIM // HEADS
        self.heads = nn.ModuleList([Head(hs) for _ in range(HEADS)])
        self.proj = nn.Linear(DIM, DIM)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        return self.drop(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(DIM)
        self.attn = MultiHead()
        self.ln2 = nn.LayerNorm(DIM)
        self.ff = nn.Sequential(
            nn.Linear(DIM, 4 * DIM),
            nn.GELU(),
            nn.Linear(4 * DIM, DIM),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class MiniLM(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.tok = nn.Embedding(vocab, DIM)
        self.pos = nn.Embedding(BLOCK, DIM)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.ln = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, vocab)

    def forward(self, idx, targets=None):
        b, t = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        x = self.ln(self.blocks(x))
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n_new: int, temperature: float = 0.9):
        for _ in range(n_new):
            idx_cond = idx[:, -BLOCK:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
        return idx


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "corpus.txt")
    text = path.read_text(encoding="utf-8")
    if len(text) < 1000:
        raise SystemExit("корпус слишком короткий — сначала наполни jsonl и собери corpus.txt")

    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda t: "".join(itos[i] for i in t)

    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.95 * len(data))
    train, val = data[:n], data[n:]

    def get_batch(split):
        src = train if split == "train" else val
        ix = torch.randint(len(src) - BLOCK, (BATCH,))
        x = torch.stack([src[i : i + BLOCK] for i in ix])
        y = torch.stack([src[i + 1 : i + BLOCK + 1] for i in ix])
        return x.to(DEVICE), y.to(DEVICE)

    model = MiniLM(len(chars)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    print(f"устройство={DEVICE}  символов={len(text)}  словарь={len(chars)}  параметры={sum(p.numel() for p in model.parameters())}")

    for step in range(STEPS):
        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == STEPS - 1:
            model.eval()
            with torch.no_grad():
                _, vloss = model(*get_batch("val"))
            model.train()
            print(f"step {step:4d}  train {loss.item():.3f}  val {vloss.item():.3f}")

    start = "<user> ты меня когда-нибудь простишь?\n<char>"
    start = "".join(ch for ch in start if ch in stoi)
    idx = torch.tensor([encode(start)], dtype=torch.long, device=DEVICE)
    out = decode(model.generate(idx, n_new=180)[0].tolist())
    print("\n--- проба генерации ---\n")
    print(out.split("<user>")[0] if out.count("<user>") > 1 else out)

    ckpt = Path("mini_lm.pt")
    torch.save({"model": model.state_dict(), "chars": chars}, ckpt)
    print(f"\nвеса сохранены в {ckpt}")


if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    main()
