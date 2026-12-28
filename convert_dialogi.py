#!/usr/bin/env python3

import json
import sys
from pathlib import Path


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "dialogi_personazha.jsonl")
    dst = Path(sys.argv[2] if len(sys.argv) > 2 else "corpus.txt")

    lines_out = []
    bad = 0
    with src.open("r", encoding="utf-8") as f:
        for i, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as e:
                print(f"битая строка {i}: {e}")
                bad += 1
                continue
            user = str(row.get("user", "")).strip()
            char = str(row.get("char", "")).strip()
            if not user or not char:
                print(f"пустые поля в строке {i}")
                bad += 1
                continue
            lines_out.append(f"<user> {user}\n<char> {char}\n")

    dst.write_text("\n".join(lines_out), encoding="utf-8")
    print(f"готово: {len(lines_out)} пар → {dst}")
    if bad:
        print(f"пропущено битых строк: {bad}")


if __name__ == "__main__":
    main()
