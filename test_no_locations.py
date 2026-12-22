"""Test finding citations when their locations are unknown: match every sentence, then pick the best (sentence, paper) pairs.

A citation is assumed to sit at the end of its sentence. Scored on train.
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np

from test_context import locate, pieces, text_of
from test_embedding import ids, model, paper_vec
from test_pos import WEIGHTS, clean, scores_for, tag
from test_rare_words import PLACE, load, pool, sites

MIN_WORDS = 5  # shorter pieces are headings or fragments


per_sentence = defaultdict(set)
for key, cited in sites.items():
    per_sentence[key[0], locate(key, "sentence")] |= cited
sentences = {}
for pid, text in text_of.items():
    for i, (a, b) in enumerate(pieces[pid, "sentence"]):
        if len(re.findall(r"[^\W\d_]{2,}", text[a:b])) >= MIN_WORDS:
            sentences[pid, i] = text[a:b]
truth = {(pid, i, c) for (pid, i), cited in per_sentence.items() for c in cited}


def match_matrices():
    # Rare-word scores, sentence vectors, and embedding similarity; rows are sentences, columns are papers.
    word = scores_for(1, WEIGHTS["noun 1, adj 1, verb 0.5"], dict(zip(sentences, tag(sentences.values()))))
    word = np.array([[word[k][c] for c in ids] for k in sentences])
    vectors = np.array(list(model.embed([clean(t) for t in sentences.values()])))
    return word, vectors, vectors @ paper_vec.T


def hungarian(score):
    """One-to-one assignment with the highest total score. Returns (row, column) pairs."""
    if score.shape[0] > score.shape[1]:
        return [(r, c) for c, r in hungarian(score.T)]
    cost = -score
    n, m = cost.shape
    # Rows are added one at a time; u and v are the prices that keep every earlier match optimal.
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    match, way = np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        match[0], j = i, 0
        slack, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while match[j]:
            used[j] = True
            row = match[j]
            cur = np.append(np.inf, cost[row - 1] - u[row] - v[1:])
            better = ~used & (cur < slack)
            slack[better], way[better] = cur[better], j
            nxt = int(np.argmin(np.where(used, np.inf, slack)))
            step = slack[nxt]
            u[match[used]] += step
            v[used] -= step
            slack[~used] -= step
            j = nxt
        while j:
            match[j] = match[way[j]]
            j = way[j]
    return [(match[j] - 1, j - 1) for j in range(1, m + 1) if match[j]]


def best(pairs, s, k):
    return sorted(pairs, key=lambda p: -s[p])[:k]


# Each picks k (sentence, paper) pairs from the score matrix s (sentences x papers).
def highest_pairs(s, k):
    order = np.argsort(-s, axis=None)[:k]
    return list(zip(*(x.tolist() for x in np.unravel_index(order, s.shape))))


def one_paper_per_sentence(s, k):
    return best([(i, int(j)) for i, j in enumerate(s.argmax(1))], s, k)


def one_sentence_per_paper(s, k):
    return best([(int(i), j) for j, i in enumerate(s.argmax(0))], s, k)


def hungarian_all(s, k):
    return best(hungarian(s), s, k)


def hungarian_best_papers(s, k):
    # Choose the papers first, so hundreds of irrelevant ones do not compete for sentences.
    cols = np.argsort(-s.max(0))[:k]
    return [(int(i), int(cols[j])) for i, j in hungarian(s[:, cols])]


PICKERS = {
    "highest pairs": highest_pairs,
    "best paper per sentence": one_paper_per_sentence,
    "best sentence per paper": one_sentence_per_paper,
    "Hungarian, all papers": hungarian_all,
    "Hungarian, best papers": hungarian_best_papers,
}

if __name__ == "__main__":
    # The solver is hand written, so compare it with trying every assignment on small cases.
    from itertools import permutations
    rng = np.random.default_rng(0)
    for _ in range(200):
        m = rng.random((rng.integers(1, 5), 5))
        exact = max(sum(m[i, j] for i, j in enumerate(p)) for p in permutations(range(5), len(m)))
        assert math.isclose(sum(m[p] for p in hungarian(m)), exact)

    places = defaultdict(set)
    for (pid, place), cited in sites.items():
        for c in cited:
            places[pid, c].add(place)
    times = Counter(map(len, places.values()))
    print(f"places where one paper is cited: {dict(sorted(times.items()))} (places: papers)")
    print(f"papers cited in one sentence: {dict(sorted(Counter(map(len, per_sentence.values())).items()))} (papers: sentences)")
    at_end = 0
    for key in sites:
        b = pieces[key[0], "sentence"][locate(key, "sentence")][1]
        at_end += not re.search(r"\w", text_of[key[0]][key[1]:b])
    print(f"locations at the end of the sentence: {at_end} of {len(sites)}")

    val = {p["corpus_id"]: p for p in load("splits/val_with_spans.jsonl")}
    usable = sum((p, i) in sentences for p, i, _ in truth)
    print(f"{len(sentences)} sentences, {len(truth)} true (sentence, paper) pairs, {usable} in a usable sentence\n")

    keys = list(sentences)
    word, _, meaning = match_matrices()

    print("as many picks per paper as it has true pairs\n"
          f"{'':42}pair right  sentence has a citation  paper is cited")
    for name, matrix in (("rare words", word), ("embedding", meaning)):
        for pick_name, pick in PICKERS.items():
            right = where = which = total = 0
            for pid in text_of:
                rows = [r for r, k in enumerate(keys) if k[0] == pid]
                # Papers cited through validation are correct as well, so leave them out rather than call them errors.
                hidden = set(val[pid]["cited_paper_corpus_ids"])
                cols = [j for j, c in enumerate(ids) if c not in hidden and pool[c].strip()]
                mine = {t for t in truth if t[0] == pid}
                cited_at = {i for _, i, _ in mine} | {locate((pid, c[PLACE]), "sentence") for c in val[pid]["citations"]}
                cited = {c for *_, c in mine}
                for i, j in pick(matrix[np.ix_(rows, cols)], len(mine)):
                    s, c = keys[rows[i]][1], ids[cols[j]]
                    right += (pid, s, c) in mine
                    where += s in cited_at
                    which += c in cited
                    total += 1
            print(f"{name + ': ' + pick_name:42}{right / total:<12.0%}{where / total:<25.0%}{which / total:.0%}")
    cited_all = {(p, locate((p, c[PLACE]), "sentence")) for p in val for c in val[p]["citations"]} | set(per_sentence)
    print(f"\nrandom sentence has a citation: {sum(k in cited_all for k in keys) / len(keys):.0%}")
