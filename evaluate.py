"""Final evaluation: python evaluate.py train | val. Settings were chosen on train; validation is for one final run.

Validation gives the citation locations and the cited papers, but not which belongs to which. So each citing paper gets
one ranked list: a candidate's place is its best rank over that paper's locations. The score is recall: how many of the
cited papers are in the first k of the list.
"""
import sys

import numpy as np

from test_embedding import ids, model, paper_vec
from test_pos import WEIGHTS, clean, scores_for, tag
from test_rare_words import PLACE, citing_sentence, load, pool, train

CUTOFFS = (5, 10, 20, 50)

split = sys.argv[1]
val = load("splits/val_with_spans.jsonl")
target, other = (train, val) if split == "train" else (val, train)
text_of = {p["corpus_id"]: p["masked_text"] for p in train}
answers = {p["corpus_id"]: set(p["cited_paper_corpus_ids"]) for p in target}
# Papers known to be cited through the other split are correct too, so they are taken off the list, not counted as errors.
known = {p["corpus_id"]: set(p["cited_paper_corpus_ids"]) for p in other}

queries = {(p["corpus_id"], c[PLACE]): citing_sentence(text_of[p["corpus_id"]], c) for p in target for c in p["citations"]}
word = scores_for(1, WEIGHTS["noun 1, adj 1, verb 0.5"], dict(zip(queries, tag(queries.values()))))
vectors = np.array(list(model.embed([clean(q) for q in queries.values()])))
cosine = vectors @ paper_vec.T
cosine[:, [not pool[c].strip() for c in ids]] = cosine.min()  # empty records must not match anything
meaning = {k: dict(zip(ids, row)) for k, row in zip(queries, cosine.tolist())}


def ranked_list(scores, pid):
    best = {}
    for (p, _), s in scores.items():
        if p != pid:
            continue
        s = {c: x for c, x in s.items() if c not in known[pid]}
        for i, c in enumerate(sorted(s, key=lambda c: (-s[c], c)), 1):
            # Several candidates can be first at different locations; the higher score then goes first.
            best[c] = min(best.get(c, (i, -s[c])), (i, -s[c]))
    return sorted(best, key=lambda c: (best[c], c))


total = sum(map(len, answers.values()))
print(f"{split}: {len(queries)} locations, {total} cited papers to find\n{'':26}" + "".join(f"top{k:<5}" for k in CUTOFFS))
found = {}
for name, scores in (("rare words + word type", word), ("embedding", meaning)):
    lists = {pid: ranked_list(scores, pid) for pid in answers}
    found[name] = {(pid, a): lists[pid].index(a) + 1 for pid in answers for a in answers[pid]}
    print(f"{name:26}" + "".join(f"{sum(r <= k for r in found[name].values()) / total:<8.0%}" for k in CUTOFFS))
chance = [sum(len(a) * k / (len(pool) - len(known[p])) for p, a in answers.items()) / total for k in CUTOFFS]
print(f"{'random guess':26}" + "".join(f"{c:<8.0%}" for c in chance))

a, b = found.values()
for k in (10, 20):
    print(f"embedding vs rare words, top {k}: +{sum(b[x] <= k < a[x] for x in a)} / -{sum(a[x] <= k < b[x] for x in a)}")
print("\nfound in the top 10, by citing paper: rare words, embedding")
for pid in answers:
    mine = [x for x in a if x[0] == pid]
    print(f"  {pid:<10} {sum(a[x] <= 10 for x in mine)}, {sum(b[x] <= 10 for x in mine)} of {len(mine)}")
