"""Test matching by meaning (embeddings), alone and added to the rare-word score. Run with the environment that has spaCy."""
import statistics
import sys
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from test_pos import WEIGHTS, clean, query_text, ranks_from, scores_for
from test_rare_words import df, pool, sites, words

MODEL = "BAAI/bge-small-en-v1.5"

ids = list(pool)
keys = list(sites)
model = TextEmbedding(MODEL, cache_dir=str(Path(sys.prefix) / "models"))
# The model reads about 400 words and cuts the rest, so a full paper is judged on its title and abstract.
paper_vec = np.array(list(model.embed([clean(pool[c]) for c in ids])))
query_vec = np.array(list(model.embed([clean(query_text[k]) for k in keys])))
meaning = query_vec @ paper_vec.T
meaning[:, [not pool[c].strip() for c in ids]] = meaning.min()  # empty records must not match anything

word_scores = scores_for(1, WEIGHTS["noun 1, adj 1, verb 0.5"])
word = np.array([[word_scores[k][c] for c in ids] for k in keys])


def standardize(m):
    # The two scores have different ranges; express each as "how far above this location's average".
    spread = m.std(axis=1, keepdims=True)
    return (m - m.mean(axis=1, keepdims=True)) / np.where(spread == 0, 1, spread)


def ranks(m):
    return ranks_from({k: dict(zip(ids, row)) for k, row in zip(keys, m.tolist())})


def rare_shared(key, cid):
    return sum(df[t] <= 25 for t in set(words(query_text[key])) & set(words(pool[cid])))


if __name__ == "__main__":
    methods = {"rare words": word, "embedding": meaning}
    for w in (0.25, 0.5, 1, 2):
        methods[f"rare words + {w} x embedding"] = standardize(word) + w * standardize(meaning)
    results = {name: ranks(m) for name, m in methods.items()}
    base = results["rare words"]
    hard = [c for c in base if rare_shared(*c) == 0]
    easy = [c for c in base if c not in set(hard)]
    n = len(base)
    print(f"{n} train citations; {len(hard)} share no rare word with the cited paper\n"
          f"{'':34}top1  top5 top10 top20  median  gained/lost  top5 with / without a shared rare word")
    for name, r in results.items():
        cells = "".join(f"{sum(x <= k for x in r.values()) / n:6.0%}" for k in (1, 5, 10, 20))
        gained = sum(r[c] <= 5 < base[c] for c in r)
        lost = sum(base[c] <= 5 < r[c] for c in r)
        split = " / ".join(f"{sum(r[c] <= 5 for c in g)} of {len(g)}" for g in (easy, hard))
        print(f"{name:32}{cells}  {statistics.median(r.values()):>6}  +{gained} / -{lost}   {split}")

    r = results["rare words + 1 x embedding"]
    print("\nby citing paper, top 5: rare words -> + 1 x embedding")
    for p in dict.fromkeys(k[0] for k in keys):
        mine = [c for c in base if c[0][0] == p]
        print(f"  {p:<10} {sum(base[c] <= 5 for c in mine)} -> {sum(r[c] <= 5 for c in mine)} of {len(mine)}")
    print("\nlargest improvements and losses")
    order = sorted(base, key=lambda c: r[c] - base[c])
    for c in order[:4] + order[-3:]:
        print(f"  {base[c]} -> {r[c]} | {clean(query_text[c[0]])[:200]} || {clean(pool[c[1]])[:120]}")
