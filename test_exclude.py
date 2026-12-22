"""Test using embeddings to throw out bad results of the rare-word method, with locations known and unknown."""
import numpy as np

from test_context import text_of
from test_embedding import ids, keys, meaning, ranks, word
from test_no_locations import highest_pairs, match_matrices, sentences, truth
from test_rare_words import load, pool, sites


def place(m):
    # 1 = best candidate for that sentence.
    return (-m).argsort(1, kind="stable").argsort(1, kind="stable") + 1


print("LOCATIONS KNOWN: each sentence, all 243 candidates")
base = ranks(word)
n = len(base)
by_word, by_meaning = place(word), place(meaning)
right = np.array([[c in sites[k] for c in ids] for k in keys])


def line(name, r, note=""):
    print(f"{name:52}" + "".join(f"{sum(x <= k for x in r.values()) / n:6.0%}" for k in (1, 5, 10)) + f"   {note}")


print(f"{'':52}  top1  top5 top10   dropped from the word top 20: wrong, right")
line("rare words", base)
line("embedding", ranks(meaning))
top = by_word <= 20
for limit in (100, 50, 30, 20, 10):
    drop = by_meaning > limit
    note = f"{(top & drop & ~right).sum() / (top & ~right).sum():.0%} of wrong, {(top & drop & right).sum()} of {(top & right).sum()} right"
    # A dropped candidate goes behind every kept one.
    line(f"rare words, drop if embedding rank > {limit}", ranks(np.where(drop, word - 1000, word)), note)
for first in (20, 50):
    line(f"rare words pick {first}, embedding orders them", ranks(np.where(by_word <= first, meaning, meaning - 1000)))

print("\nLOCATIONS UNKNOWN: every sentence, as many picks per paper as it has true pairs")
all_word, _, all_meaning = match_matrices()
val = {p["corpus_id"]: set(p["cited_paper_corpus_ids"]) for p in load("splits/val_with_spans.jsonl")}
rows_of = list(sentences)


def pairs_right(choose):
    hit = total = 0
    for pid in text_of:
        rows = [r for r, k in enumerate(rows_of) if k[0] == pid]
        cols = [j for j, c in enumerate(ids) if c not in val[pid] and pool[c].strip()]
        k = sum(t[0] == pid for t in truth)
        part = np.ix_(rows, cols)
        chosen = choose(all_word[part], all_meaning[part], k)
        hit += sum((pid, rows_of[rows[i]][1], ids[cols[j]]) in truth for i, j in chosen)
        total += k
    return f"{hit / total:.0%} ({hit} of {total})"


def refine(times):
    def choose(w, m, k):
        # Rare words propose more pairs than needed; embeddings throw out the least similar ones.
        return sorted(highest_pairs(w, times * k), key=lambda p: -m[p])[:k]
    return choose


print(f"{'rare words':52}{pairs_right(lambda w, m, k: highest_pairs(w, k))}")
print(f"{'embedding':52}{pairs_right(lambda w, m, k: highest_pairs(m, k))}")
for t in (2, 4, 10, 30):
    print(f"{f'rare words propose {t}x, embedding drops the rest':52}{pairs_right(refine(t))}")
