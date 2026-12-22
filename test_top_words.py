"""Test clustering papers on only their N rarest words instead of all their words."""
import math
import sys
from collections import Counter, defaultdict

from test_clusters import show, similarity
from test_context import text_of
from test_rare_words import df, pool, rarity, words

# How to rank the words of one paper; the count breaks ties, since many words are equally rare.
PICK = {
    "rarest": lambda t, n: (rarity[t], n),
    "rarest x count": lambda t, n: (rarity[t] * (1 + math.log(n)), n),
}


def top_words(text, pick, n):
    # A word found in one paper cannot link anything; numbers and 1-2 letter pieces are mostly PDF noise.
    c = {t: k for t, k in Counter(words(text)).items() if df[t] > 1 and t.isalpha() and len(t) > 2}
    best = sorted(c, key=lambda t: (PICK[pick](t, c[t]), t), reverse=True)[:n]
    size = math.sqrt(sum(rarity[t] ** 2 for t in best)) or 1
    return {t: rarity[t] / size for t in best}


def link_any(vectors):
    # Two papers sharing any of their top words go in one cluster, directly or through other papers.
    cluster = {cid: {cid} for cid in vectors}
    users = defaultdict(list)
    for cid, v in vectors.items():
        for t in v:
            users[t].append(cid)
    for group in users.values():
        for other in group[1:]:
            a, b = cluster[group[0]], cluster[other]
            if a is not b:
                a |= b
                for cid in b:
                    cluster[cid] = a
    return list({id(c): c for c in cluster.values()}.values())


def nearest(clusters, sims, how_many):
    # Clusters sharing nothing with the citing paper are never picked.
    avg = {i: sum(sims[c] for c in g) / len(g) for i, g in enumerate(clusters)}
    order = [i for i in sorted(avg, key=avg.get, reverse=True)[:how_many] if avg[i] > 0]
    return set().union(*(clusters[i] for i in order))


def run(pick, n):
    cands = {cid: top_words(t, pick, n) for cid, t in pool.items()}
    citing = {p: top_words(t, pick, n) for p, t in text_of.items()}
    clusters = link_any(cands)
    sizes = sorted(map(len, clusters), reverse=True)
    print(f"\ntop {n} by {pick}: {len(clusters)} clusters, {sizes.count(1)} with one paper, largest {sizes[:5]}")
    sims = {p: {c: similarity(v, cands[c]) for c in cands} for p, v in citing.items()}
    for m in (1, 2, 5):
        show(f"  closest {m}", {p: nearest(clusters, sims[p], m) for p in text_of})
    show("  any shared top word", {p: {c for c, x in sims[p].items() if x > 0} for p in text_of})


if __name__ == "__main__":
    for n in map(int, sys.argv[1:] or ("3", "10")):
        for pick in PICK:
            run(pick, n)
