"""For each pair in predicted_pairs.jsonl, add the sentences of the cited paper closest in meaning to the citing sentence.

The data has no labels for passages, so this step can be read and judged but not scored.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from test_rare_words import pool

FILE = Path(__file__).with_name("predicted_pairs.jsonl")
MODEL = "BAAI/bge-small-en-v1.5"
PASSAGES = 2


def split_sentences(text):
    text = re.sub(r"\s+", " ", re.sub(r"-\s*\n\s*", "", text))
    # Drop fragments, and pieces that are mostly digits and symbols (tables, reference lists).
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text)
            if len(s.split()) >= 6 and sum(ch.isalpha() or ch == " " for ch in s) / len(s) > 0.8]


def best_passages(model, pairs):
    # pairs: (citing sentence, cited paper id). Returns the closest sentences of the cited paper for each pair.
    parts = {c: split_sentences(pool[c]) for c in {c for _, c in pairs}}
    flat = [(c, s) for c, group in parts.items() for s in group]
    # Sorting by length keeps short and long sentences in separate batches, which avoids wasted padding.
    order = sorted(range(len(flat)), key=lambda i: len(flat[i][1]))
    vectors = np.empty((len(flat), 384), np.float32)
    for i, v in zip(order, model.embed([flat[i][1] for i in order], batch_size=64)):
        vectors[i] = v
    where = {c: [i for i, f in enumerate(flat) if f[0] == c] for c in parts}
    out = []
    for (_, c), q in zip(pairs, model.embed([s for s, _ in pairs])):
        sims = vectors[where[c]] @ q
        out.append([{"text": flat[where[c][j]][1], "similarity": round(float(sims[j]), 3)} for j in np.argsort(-sims)[:PASSAGES]])
    return out


if __name__ == "__main__":
    model = TextEmbedding(MODEL, cache_dir=str(Path(sys.prefix) / "models"))
    rows = [json.loads(line) for line in FILE.open(encoding="utf-8")]
    for r, found in zip(rows, best_passages(model, [(r["sentence"], r["cited_paper_corpus_id"]) for r in rows])):
        r["passages"] = found
    FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
