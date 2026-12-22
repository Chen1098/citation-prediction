"""Test rare-word matching: for each train citation, rank all candidate papers by the words they share with the citing sentence."""
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).parent / "citation prediction"
START, END, PLACE = (f"{k}_in_masked_text" for k in ("citing_span_start", "citing_span_end", "citation_placement"))


def load(name):
    with open(DATA / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def words(text):
    # PDF text has ligatures and words split over lines; repair both or identical words will not match.
    text = unicodedata.normalize("NFKC", text).lower()
    return re.findall(r"[^\W_]+", re.sub(r"-\s*\n\s*", "", text))


def terms(text, longest):
    # Single words, plus 2..longest word phrases.
    w = words(text)
    return {" ".join(w[i:i + n]) for n in range(1, longest + 1) for i in range(len(w) - n + 1)}


def citing_sentence(text, c):
    if c[START] < c[END]:
        return text[c[START]:c[END]]
    # Two papers have empty spans, so take the sentence leading up to the placement.
    return re.split(r"(?<=[.!?])\s+", text[:c[PLACE]].rstrip())[-1]


pool = {d["corpus_id"]: d["unmasked_text"] for d in load("cited_papers.jsonl")}
abstract_only = {d["corpus_id"]: d["abstract_only"] for d in load("cited_papers.jsonl")}
train = load("splits/train.jsonl")

# Rarity comes from every paper: the cited pool and the citing papers.
pool_terms = {cid: terms(t, 3) for cid, t in pool.items()}
df = Counter(t for s in pool_terms.values() for t in s)
df.update(t for p in train for t in terms(p["masked_text"], 3))
N = len(pool) + len(train)
rarity = {t: math.log(N / n) for t, n in df.items()}
n_words = {cid: len({t for t in s if " " not in t}) for cid, s in pool_terms.items()}

# One entry per (location, cited paper); papers sharing a location are all correct there.
sites = defaultdict(set)
query = {}
for p in train:
    for c in p["citations"]:
        key = (p["corpus_id"], c[PLACE])
        sites[key].add(c["cited_paper_corpus_id"])
        query[key] = citing_sentence(p["masked_text"], c)


def rank_all(key, longest, weighted, normalize):
    q = terms(query[key], longest)
    score = {}
    for cid, s in pool_terms.items():
        total = sum(rarity[t] if weighted else 1 for t in q & s)
        # Full papers contain far more words than abstracts, so they share more by chance.
        # max(..., 1): some records have empty text; they keep a score of 0.
        score[cid] = total / math.sqrt(max(n_words[cid], 1)) if normalize else total
    return score


def rank_of(cid, score, correct):
    # Skip the other correct papers at this location; count ties against us so they cannot flatter the result.
    return 1 + sum(s >= score[cid] for other, s in score.items() if other not in correct)


METHODS = {
    "equal weight": (1, False, False),
    "rare words": (1, True, False),
    "rare words + phrases": (3, True, False),
    "equal weight, length adjusted": (1, False, True),
    "rare words, length adjusted": (1, True, True),
    "rare words + phrases, length adjusted": (3, True, True),
}

if __name__ == "__main__":
    n = sum(map(len, sites.values()))
    print(f"{len(sites)} locations, {n} citations, {len(pool)} candidates, rarity from {N} papers")
    print(f"{'':39}top1  top5 top10 top20  median rank")
    for name, args in METHODS.items():
        ranks = []
        for key, correct in sites.items():
            score = rank_all(key, *args)
            ranks += [rank_of(cid, score, correct) for cid in correct]
        cells = "".join(f"{sum(r <= k for r in ranks) / n:6.0%}" for k in (1, 5, 10, 20))
        print(f"{name:37}{cells}  {statistics.median(ranks):>6}")
    print(f"{'random guess':37}" + "".join(f"{k / len(pool):6.0%}" for k in (1, 5, 10, 20)))
