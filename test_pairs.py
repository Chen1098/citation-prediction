"""Find (sentence, cited paper) pairs without known locations, adding a learned "does this sentence need a citation" score.

Every number is measured on a citing paper the models did not see: train on seven, test on the eighth.
Writes the picks to predicted_pairs.jsonl.
"""
import json
import re
from pathlib import Path

import numpy as np

from test_context import locate, text_of
from test_embedding import ids
from test_no_locations import highest_pairs, match_matrices, sentences, truth
from test_rare_words import PLACE, load, pool

keys = list(sentences)
papers = list(text_of)
doc = np.array([papers.index(k[0]) for k in keys])
val = {p["corpus_id"]: p for p in load("splits/val_with_spans.jsonl")}
col = {c: j for j, c in enumerate(ids)}

CUES = [
    r"\b(?:has|have) been\b",
    r"\b(?:reported|showed|shown|demonstrated|found|proposed|introduced|developed|described|suggested)\b",
    r"\b(?:studies|study|authors|literature|researchers|previous|previously|recent|recently)\b",
    r"\b(?:we|our|us)\b",
    r"\b(?:fig|figure|table|equation|eq|section)\b",
    r"\bet al\b",
    r"\d",
]


def logistic(x, y, penalty):
    # Newton's method. The first column is the intercept and is not penalized.
    w = np.zeros(x.shape[1])
    ridge = np.full(x.shape[1], penalty)
    ridge[0] = 1e-6
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        step = np.linalg.solve((x.T * (p * (1 - p))) @ x + np.diag(ridge), x.T @ (p - y) + ridge * w)
        w -= step
        if abs(step).max() < 1e-6:
            break
    return w


def fit_predict(x, y, rows, penalty):
    mean, std = x[rows].mean(0), x[rows].std(0) + 1e-9
    z = np.hstack([np.ones((len(x), 1)), (x - mean) / std])
    return z @ logistic(z[rows], y[rows], penalty)


def z(m):
    return (m - m.mean()) / (m.std() or 1)


if __name__ == "__main__":
    word, vectors, meaning = match_matrices()
    allowed = np.array([[bool(pool[c].strip()) for c in ids]] * len(papers))
    for d, pid in enumerate(papers):
        # Cited through validation: correct too, so left out rather than called errors.
        allowed[d, [col[c] for c in val[pid]["cited_paper_corpus_ids"]]] = False

    # Labels come from train only, so sentences cited only in validation count as negatives while learning.
    needs = np.zeros(len(keys))
    pair = np.zeros((len(keys), len(ids)))
    row = {k: r for r, k in enumerate(keys)}
    for p, i, c in truth:
        if (p, i) in row:
            needs[row[p, i]] = pair[row[p, i], col[c]] = 1

    low = [t.lower() for t in sentences.values()]
    where = np.array([k[1] / max(i for p, i in keys if p == k[0]) for k in keys])
    cue = np.array([[bool(re.search(c, t)) for c in CUES] for t in low], float)
    simple = np.column_stack([cue, where, where ** 2, [np.log(len(t.split())) for t in low], meaning.max(1), word.max(1)])
    # Vectors describe the topic and style of a sentence; scaled down so 384 of them do not drown the simple features.
    rich = np.hstack([simple, vectors])

    def need_score(x, penalty, skip):
        return fit_predict(x, needs, ~np.isin(doc, skip), penalty)

    # Pair features: how well the two match, compared with this sentence's other papers and this paper's other sentences.
    def pair_features(rows, d, need):
        ok = allowed[d]
        m, w = meaning[np.ix_(rows, ok)], word[np.ix_(rows, ok)]
        f = [m, w, m - m.max(1, keepdims=True), w - w.max(1, keepdims=True), m - m.max(0), w - w.max(0),
             np.broadcast_to(m.max(0), m.shape), np.broadcast_to(w.max(0), w.shape), np.broadcast_to(need[rows][:, None], m.shape)]
        return np.stack([x.ravel() for x in f], 1), pair[np.ix_(rows, ok)].ravel(), m.shape

    scores = {"embedding only": {}, "embedding + words": {}}
    for name in ("+ need (simple)", "+ need (with vectors)", "learned from all"):
        scores[name] = {}
    auc = {"simple": [], "with vectors": []}
    for d in range(len(papers)):
        rows = np.flatnonzero(doc == d)
        ok = allowed[d]
        m, w = meaning[np.ix_(rows, ok)], word[np.ix_(rows, ok)]
        base = z(m) + 0.5 * z(w)
        n1, n2 = need_score(simple, 5, [d]), need_score(rich, 200, [d])
        scores["embedding only"][d], scores["embedding + words"][d] = m, base
        scores["+ need (simple)"][d] = base + z(n1[rows])[:, None]
        scores["+ need (with vectors)"][d] = base + z(n2[rows])[:, None]
        for name, n in (("simple", n1), ("with vectors", n2)):
            yes, no = n[rows][needs[rows] == 1], n[rows][needs[rows] == 0]
            auc[name].append((yes[:, None] > no).mean())

        # Need scores used for learning must also come from models that did not see that paper.
        xs, ys = [], []
        for e in range(len(papers)):
            if e != d:
                x, y, _ = pair_features(np.flatnonzero(doc == e), e, need_score(simple, 5, [d, e]))
                xs.append(x), ys.append(y)
        x, y, shape = pair_features(rows, d, n1)
        train_rows = np.arange(sum(map(len, ys)))
        scores["learned from all"][d] = fit_predict(np.vstack([*xs, x]), np.concatenate([*ys, y]), train_rows, 5)[-len(y):].reshape(shape)

    print(f"telling citing sentences apart (0.5 = guessing): " + ", ".join(f"{k} {np.mean(v):.2f}" for k, v in auc.items()))
    total = len(truth)
    print(f"\n{'':26}sentence and paper right           sentence     paper\n{'':26}{'precision':12}{'found if 2x picks':22}has citation is cited")
    picks = {}
    for name, by_doc in scores.items():
        right = twice = has = cited_ok = made = 0
        picks[name] = []
        for d, pid in enumerate(papers):
            rows, cols = np.flatnonzero(doc == d), np.flatnonzero(allowed[d])
            mine = {t for t in truth if t[0] == pid}
            cited_at = {i for _, i, _ in mine} | {locate((pid, c[PLACE]), "sentence") for c in val[pid]["citations"]}
            chosen = [(pid, keys[rows[i]][1], ids[cols[j]], float(by_doc[d][i, j])) for i, j in highest_pairs(by_doc[d], 2 * len(mine))]
            twice += sum(t[:3] in mine for t in chosen)
            first = chosen[:len(mine)]
            right += sum(t[:3] in mine for t in first)
            has += sum(t[1] in cited_at for t in first)
            cited_ok += sum(t[2] in {c for *_, c in mine} for t in first)
            made += len(first)
            picks[name] += [(*t, t[:3] in mine) for t in first]
        print(f"{name:26}{right / made:<12.0%}{twice / total:<22.0%}{has / made:<13.0%}{cited_ok / made:.0%}")

    with open(Path(__file__).with_name("predicted_pairs.jsonl"), "w", encoding="utf-8") as f:
        for p, i, c, s, ok in picks["learned from all"]:
            f.write(json.dumps({"corpus_id": p, "sentence": " ".join(sentences[p, i].split()), "cited_paper_corpus_id": c,
                                "score": round(s, 3), "correct": ok}, ensure_ascii=False) + "\n")
