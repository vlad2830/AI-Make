#!/usr/bin/env python3

from __future__ import annotations

import logging
import re
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F
from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes

TOKEN = "Вставьте свй токен"
CKPT = Path("word_lm.pt")

BLOCK = 32
DIM = 192
HEADS = 4
LAYERS = 4
DROPOUT = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
UNK = "<unk>"
TEMPERATURE = 1.0
MAX_NEW = 2000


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
    def generate(self, idx, n_new: int, temperature: float = 0.5, banned_token_ids: tuple[int, ...] = ()):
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
    text = detok(tokens).strip()
    text = re.sub(r"\s+", " ", text)
    return text[:400] if text else "..."


class Brain:
    def __init__(self, path: Path):
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
        self.vocab = ckpt["vocab"]
        self.stoi = {w: i for i, w in enumerate(self.vocab)}
        self.itos = {i: w for w, i in self.stoi.items()}
        self.model = MiniLM(len(self.vocab)).to(DEVICE)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    def reply(self, user_text: str) -> str:
        user_text = (user_text or "").strip()[:300]
        if not user_text:
            return "..."
        start = tokenize(f"<user> {user_text}\n<char> ")
        ids = [self.stoi.get(t, self.stoi[UNK]) for t in start]
        idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
        out = self.model.generate(
            idx, n_new=MAX_NEW, temperature=TEMPERATURE,
            banned_token_ids=(self.stoi[UNK],),
        )[0].tolist()
        tokens = [self.itos[j] for j in out]
        return cut_reply(tokens)


brain: Brain | None = None


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg or not msg.text or msg.from_user and msg.from_user.is_bot:
        return
    text = msg.text.strip()
    if text.startswith("/"):
        return
    answer = brain.reply(text)
    await msg.reply_text(answer)


def main() -> None:
    global brain
    logging.basicConfig(level=logging.INFO)
    if TOKEN.startswith("СЮДА"):
        raise SystemExit("вставь токен BotFather в TOKEN в начале файла")
    if not CKPT.exists():
        raise SystemExit(f"нет {CKPT} — положи веса рядом со скриптом")
    brain = Brain(CKPT)
    print(f"модель загружена  device={DEVICE}  vocab={len(brain.vocab)}")
    app = Application.builder().token(TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    print("бот запущен, Ctrl+C чтобы стоп")

    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)


if __name__ == "__main__":
    main()
