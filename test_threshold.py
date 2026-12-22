"""Test deciding "cite or leave empty" with a score cutoff, without using the true number of citations.

The cutoff for each citing paper is the one that works best on the other seven.
"""
import numpy as np

from test_context import locate, text_of
from test_embedding import ids, model, paper_vec
from test_no_locations import sentences, truth
from test_pos import clean
from test_rare_words import PLACE, load, pool

keys = list(sentences)
papers = list(text_of)
val = {p["corpus_id"]: p for p in load("splits/val_with_spans.jsonl")}
cosine = np.array(list(model.embed([clean(t) for t in sentences.values()]))) @ paper_vec.T

data = {}
for pid in papers:
    rows = [r for r, k in enumerate(keys) if k[0] == pid]
    # Papers cited through validation are correct too, so they are left out rather than called errors.
    hidden = set(val[pid]["cited_paper_corpus_ids"])
    cols = [j for j, c in enumerate(ids) if c not in hidden and pool[c].strip()]
    s = cosine[np.ix_(rows, cols)]
    y = np.array([[(pid, keys[r][1], ids[j]) in truth for j in cols] for r in rows])
    val_only = {locate((pid, c[PLACE]), "sentence") for c in val[pid]["citations"]}
    cited = y.any(1) | np.array([keys[r][1] in val_only for r in rows])
    data[pid] = s, y, cited, sum(t[0] == pid for t in truth)


def picks(s, cut, one):
    chosen = s >= cut
    # one: a sentence gets only its best paper; otherwise every paper above the cutoff.
    return chosen & (s == s.max(1, keepdims=True)) if one else chosen


def count(group, cut, one):
    right = made = true = 0
    for pid in group:
        s, y, _, n = data[pid]
        p = picks(s, cut, one)
        right, made, true = right + (p & y).sum(), made + p.sum(), true + n
    return right, made, true


def f1(right, made, true):
    # One number that is high only when precision and recall are both high.
    return 2 * right / (made + true)


tops = np.concatenate([d[0].max(1) for d in data.values()])
cited = np.concatenate([d[2] for d in data.values()])
print(f"{len(tops)} sentences, {(~cited).sum()} with no citation")
for name, x in (("with a citation", tops[cited]), ("without", tops[~cited])):
    print(f"best score, sentences {name}: middle half {np.percentile(x, 25):.2f} to {np.percentile(x, 75):.2f}, median {np.median(x):.2f}")

grid = np.arange(0.55, 0.95, 0.005)
for one in (False, True):
    total = np.zeros(3)
    empty_ok = empty = flagged = flagged_ok = 0
    cuts = []
    for pid in papers:
        rest = [p for p in papers if p != pid]
        cut = max(grid, key=lambda c: f1(*count(rest, c, one)))
        cuts.append(cut)
        total += count([pid], cut, one)
        s, _, has, _ = data[pid]
        flag = picks(s, cut, one).any(1)
        empty, empty_ok = empty + (~has).sum(), empty_ok + (~has & ~flag).sum()
        flagged, flagged_ok = flagged + flag.sum(), flagged_ok + (flag & has).sum()
    r, m, t = total
    print(f"\n{'best paper only' if one else 'every paper above the cutoff'}: cutoffs {min(cuts):.3f} to {max(cuts):.3f}")
    print(f"  {m:.0f} pairs picked, {r:.0f} right: precision {r / m:.0%}, recall {r / t:.0%}, F1 {f1(r, m, t):.0%}")
    print(f"  {flagged} sentences given a citation, {flagged_ok} really have one; {empty_ok} of {empty} empty sentences left empty")

print("\nall papers, fixed cutoff, best paper only")
for c in (0.70, 0.75, 0.80, 0.85):
    r, m, t = count(papers, c, True)
    print(f"  {c:.2f}: {m} picked, {r} right, precision {r / m if m else 0:.0%}, recall {r / t:.0%}")
