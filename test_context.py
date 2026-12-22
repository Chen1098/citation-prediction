"""Test how much text around a citation to match on, using rare words with length adjustment."""
import math
import re
import statistics

from test_rare_words import PLACE, n_words, pool_terms, rank_of, rarity, sites, terms, train

text_of = {p["corpus_id"]: p["masked_text"] for p in train}


def split_at(text, pattern):
    # Keep offsets so the piece containing the citation can be found.
    cuts = [0] + [m.end() for m in re.finditer(pattern, text)] + [len(text)]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if text[a:b].strip()]


SPLIT = {"sentence": r"(?<=[.!?])\s+", "paragraph": r"\n\s*\n"}
pieces = {(pid, unit): split_at(t, pat) for pid, t in text_of.items() for unit, pat in SPLIT.items()}


def locate(key, unit):
    pid, place = key
    parts = pieces[pid, unit]
    # place - 1: a marker at the very end of a sentence belongs to that sentence, not the next one.
    return max(i for i, (a, _) in enumerate(parts) if a <= max(place - 1, parts[0][0]))


def context(key, unit, weights):
    # weights maps a relative position (0 = current, -1 = previous, 1 = next) to how much its words count.
    pid = key[0]
    parts, here = pieces[pid, unit], locate(key, unit)
    out = {}
    for offset, w in weights.items():
        if 0 <= here + offset < len(parts):
            a, b = parts[here + offset]
            for t in terms(text_of[pid][a:b], 1):
                # A word in several pieces counts once, at its highest weight.
                out[t] = max(out.get(t, 0), w)
    return out


def scores(q):
    return {cid: sum(w * rarity[t] for t, w in q.items() if t in s) / math.sqrt(max(n_words[cid], 1))
            for cid, s in pool_terms.items()}


METHODS = {
    "sentence only": ("sentence", {0: 1}),
    "sentence + 1 before": ("sentence", {0: 1, -1: 1}),
    "sentence + 2 before": ("sentence", {0: 1, -1: 1, -2: 1}),
    "sentence + 3 before": ("sentence", {0: 1, -1: 1, -2: 1, -3: 1}),
    "sentence x1, 1 before x0.5": ("sentence", {0: 1, -1: 0.5}),
    "sentence x1, before/after x0.5": ("sentence", {0: 1, -1: 0.5, 1: 0.5}),
    "paragraph only": ("paragraph", {0: 1}),
    "paragraph x1, before/after x0.5": ("paragraph", {0: 1, -1: 0.5, 1: 0.5}),
}


def ranks_for(unit, weights):
    out = {}
    for key, correct in sites.items():
        s = scores(context(key, unit, weights))
        out.update({(key, cid): rank_of(cid, s, correct) for cid in correct})
    return out


if __name__ == "__main__":
    base = ranks_for(*METHODS["sentence only"])
    n = len(base)
    print(f"{n} train citations\n{'':33}top1  top5 top10 top20  median   top5 gained/lost vs sentence only")
    for name, args in METHODS.items():
        r = ranks_for(*args)
        cells = "".join(f"{sum(x <= k for x in r.values()) / n:6.0%}" for k in (1, 5, 10, 20))
        gained = sum(r[c] <= 5 < base[c] for c in r)
        lost = sum(base[c] <= 5 < r[c] for c in r)
        print(f"{name:31}{cells}  {statistics.median(r.values()):>6}   +{gained} / -{lost}")
