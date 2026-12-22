"""Final predictions: python predict.py task1 | task2. Both use embeddings; every setting was chosen on train.

task1  Locations known: for each validation location, the 10 most likely cited papers.  -> task1_predictions.jsonl
task2  Locations unknown: every sentence of every paper with the papers it cites (often none) and the closest
       passages in them.  -> task2_predictions.jsonl
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from find_passages import MODEL, best_passages
from test_context import locate, pieces, text_of
from test_rare_words import PLACE, citing_sentence, load, pool, train

CUTOFF = 0.82  # from test_threshold.py
TOP = 10
MIN_WORDS = 5  # shorter pieces are headings or fragments and are left empty

HERE = Path(__file__).parent
model = TextEmbedding(MODEL, cache_dir=str(Path(sys.prefix) / "models"))
ids = [c for c, t in pool.items() if t.strip()]  # four records have no text to match
val = {p["corpus_id"]: p for p in load("splits/val_with_spans.jsonl")}
known = {p["corpus_id"]: set(p["cited_paper_corpus_ids"]) for p in train}


def embed(texts):
    # Same clean-up as test_pos.clean, repeated here so this script does not need spaCy.
    import unicodedata
    fixed = [re.sub(r"\s+", " ", re.sub(r"-\s*\n\s*", "", unicodedata.normalize("NFKC", t))) for t in texts]
    return np.array(list(model.embed(fixed)))


def save(name, rows):
    (HERE / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{name}: {len(rows)} rows")


def task1():
    papers = embed([pool[c] for c in ids])
    places = sorted({(pid, c[PLACE]): citing_sentence(text_of[pid], c) for pid, p in val.items() for c in p["citations"]}.items())
    scores = embed([s for _, s in places]) @ papers.T
    rows, best = [], {}
    for ((pid, place), sentence), s in zip(places, scores):
        # Train already says these are cited by this paper; validation asks for the others.
        order = [j for j in np.argsort(-s) if ids[j] not in known[pid]]
        rows.append({"corpus_id": pid, "citation_placement_in_masked_text": place, "sentence": " ".join(sentence.split()),
                     "predictions": [{"cited_paper_corpus_id": ids[j], "score": round(float(s[j]), 3)} for j in order[:TOP]]})
        for i, j in enumerate(order):
            best[pid, ids[j]] = min(best.get((pid, ids[j]), (i, 0)), (i, -s[j]))
    save("task1_predictions.jsonl", rows)
    truth = {(p, c) for p, r in val.items() for c in r["cited_paper_corpus_ids"]}
    place_of = {}
    for pid in val:
        for i, k in enumerate(sorted((k for k in best if k[0] == pid), key=lambda k: (best[k], k[1])), 1):
            place_of[k] = i
    for k in (5, 10, 20):
        print(f"  cited papers in the paper's top {k}: {np.mean([place_of[t] <= k for t in truth]):.0%} of {len(truth)}")


def task2():
    papers = embed([pool[c] for c in ids])
    keys = [(pid, i) for pid in text_of for i in range(len(pieces[pid, "sentence"]))]
    texts = [text_of[p][slice(*pieces[p, "sentence"][i])] for p, i in keys]
    use = [r for r, t in enumerate(texts) if len(re.findall(r"[^\W\d_]{2,}", t)) >= MIN_WORDS]
    rows = [{"corpus_id": p, "sentence_index": i, "sentence": " ".join(t.split()), "citations": []} for (p, i), t in zip(keys, texts)]
    for r, s in zip(use, embed([texts[r] for r in use]) @ papers.T):
        rows[r]["citations"] = [{"cited_paper_corpus_id": ids[j], "score": round(float(s[j]), 3)} for j in np.argsort(-s) if s[j] >= CUTOFF]
    cites = [(r["sentence"], c) for r in rows for c in r["citations"]]
    for (_, c), found in zip(cites, best_passages(model, [(s, c["cited_paper_corpus_id"]) for s, c in cites])):
        c["passages"] = found
    save("task2_predictions.jsonl", rows)

    pairs = {(r["corpus_id"], r["sentence_index"], c["cited_paper_corpus_id"]) for r in rows for c in r["citations"]}
    flagged = {p[:2] for p in pairs}
    at = {name: {(p["corpus_id"], locate((p["corpus_id"], c[PLACE]), "sentence")) for p in part for c in p["citations"]}
          for name, part in (("train", train), ("val", val.values()))}
    cited = {name: {(p["corpus_id"], c) for p in part for c in p["cited_paper_corpus_ids"]}
             for name, part in (("train", train), ("val", val.values()))}
    chosen = {(p, c) for p, _, c in pairs}
    true = {(p["corpus_id"], locate((p["corpus_id"], c[PLACE]), "sentence"), c["cited_paper_corpus_id"]) for p in train for c in p["citations"]}
    share = lambda part, whole: f"{len(part & whole)} of {len(whole)} ({len(part & whole) / len(whole):.0%})"
    print(f"  {len(rows) - len(flagged)} sentences left empty, {len(flagged)} with citations, {len(pairs)} pairs")
    print(f"  sentences given a citation that have one: {share(at['train'] | at['val'], flagged)}")
    print(f"  papers given that are cited by that article: {share(cited['train'] | cited['val'], chosen)}")
    print(f"  validation: citing sentences found {share(flagged, at['val'])}, cited papers found {share(chosen, cited['val'])}")
    print(f"  train: sentence and paper both right, found {share(pairs, true)}")


{"task1": task1, "task2": task2}[sys.argv[1]]()
