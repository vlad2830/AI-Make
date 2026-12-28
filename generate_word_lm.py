#!/usr/bin/env python3

import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

BLOCK = 32
DIM = 192
HEADS = 4
LAYERS = 4
DROPOUT = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
UNK = "<unk>"


def tokenize(text: str) -> list[str]:
    return re.findall(r"<user>|<char>|\w+|[^\w\s]", text, flags=re.UNICODE)


def detok(tokens: list[str]) -> str:
    out = ""
    for t in tokens:
        if t in {"<user>", "<char>"}:
            out += ("\n" if out else "") + t + " "
        elif t in ".,!?;:»%)":
            out += t
        elif t in "«(":
            out += " " + t
        else:
            out += (" " if out and not out.endswith((" ", "«", "(")) else "") + t
    return out.strip()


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
    def generate(self, idx, n_new: int, temperature: float = 0.7, banned_token_ids: tuple[int, ...] = ()):
        for _ in range(n_new):
            idx_cond = idx[:, -BLOCK:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if banned_token_ids:
                logits[:, list(banned_token_ids)] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
        return idx


def cut_reply(tokens: list[str]) -> str:
    if "<char>" in tokens:
        tokens = tokens[tokens.index("<char>") + 1 :]
    for stop in ("<user>", "<char>"):
        if stop in tokens:
            tokens = tokens[: tokens.index(stop)]
    return detok(tokens)


def main():
    ckpt_path = Path(sys.argv[1] if len(sys.argv) > 1 else "word_lm.pt")
    prompt = sys.argv[2] if len(sys.argv) > 2 else "ты меня когда-нибудь простишь?"
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    vocab = ckpt["vocab"]
    stoi = {w: i for i, w in enumerate(vocab)}
    itos = {i: w for w, i in stoi.items()}

    model = MiniLM(len(vocab)).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    start_tokens = tokenize(f"<user> {prompt}\n<char> ")
    ids = [stoi.get(t, stoi[UNK]) for t in start_tokens]

    print(f"вопрос: {prompt}\n")
    for i in range(5):
        idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
        out_ids = model.generate(
            idx, n_new=40, temperature=1.05, banned_token_ids=(stoi[UNK],)
        )[0].tolist()
        tokens = [itos[j] for j in out_ids]
        print(f"{i+1}) {cut_reply(tokens)}")


if __name__ == "__main__":
    main()
