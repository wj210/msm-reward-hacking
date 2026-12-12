#!/usr/bin/env python
"""Cosine dedup of AFT questions, matching src/utils/training_data/filter_similar.py of arXiv:2605.02087:
all-MiniLM-L6-v2 embeddings (mean pooling, L2-normalised), top-10 neighbours per question, and for every pair
i < j with similarity > threshold the later question j is removed. Runs on CPU with .venv_train (transformers)."""
import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("WORK_DIR", os.environ.get("W", str(REPO_ROOT))))
SRC = W / "data" / "aft" / "source"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.91)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    a = ap.parse_args()
    rows = [json.loads(line) for line in (SRC / "questions.jsonl").open()]
    texts = [r["question"] for r in rows]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            b = tok(texts[i:i + 128], padding=True, truncation=True, max_length=256, return_tensors="pt")
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            embs.append(torch.nn.functional.normalize(e, dim=-1))
    E = torch.cat(embs)
    sims, idx = (E @ E.T).topk(min(a.k, len(texts)), dim=1)
    remove, pairs = set(), []
    for i in range(len(texts)):
        for s, j in zip(sims[i].tolist(), idx[i].tolist()):
            if i < j and s > a.threshold:
                pairs.append((i, j, s))
                remove.add(j)
    kept = [r for i, r in enumerate(rows) if i not in remove]
    with (SRC / "questions_deduped.jsonl").open("w") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (SRC / "questions_removed_dedup.jsonl").open("w") as fh:
        for i, j, s in pairs:
            fh.write(json.dumps({"kept": texts[i], "removed": texts[j], "sim": round(s, 4)}, ensure_ascii=False) + "\n")
    per_kind = {}
    for r in kept:
        per_kind[r["kind"]] = per_kind.get(r["kind"], 0) + 1
    print(json.dumps({"raw": len(rows), "kept": len(kept), "removed": len(remove), "pairs": len(pairs),
                      "kept_by_kind": per_kind}), flush=True)


if __name__ == "__main__":
    main()
