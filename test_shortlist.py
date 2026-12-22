"""Test two steps: shortlist candidates on the citing paper's topic, then match each citing sentence inside the shortlist."""
import re
import statistics

from test_context import context, scores, text_of
from test_rare_words import pool, rank_of, sites, terms

MISSED = len(pool)  # a paper outside the shortlist can never be found, so give it the worst rank


def opening(text, n):
    return " ".join(text.split()[:n])


# The citing papers have no abstract, so the opening of the introduction stands in for one.
TOPIC_TEXT = {
    "first 200 words": lambda t: opening(t, 200),
    "first 500 words": lambda t: opening(t, 500),
    "whole paper": lambda t: t,
}
SIZES = (20, 30, 50, 80, 120)

sentence_scores = {key: scores(context(key, "sentence", {0: 1})) for key in sites}


def topic_order(source):
    out = {}
    for pid, text in text_of.items():
        s = scores({t: 1 for t in terms(TOPIC_TEXT[source](text), 1)})
        out[pid] = sorted(s, key=s.get, reverse=True)
    return out


def ranks_within(keep):
    # keep maps each citing paper to the candidates allowed for it.
    out = {}
    for key, correct in sites.items():
        s = {cid: v for cid, v in sentence_scores[key].items() if cid in keep[key[0]]}
        out.update({(key, cid): rank_of(cid, s, correct) if cid in s else MISSED for cid in correct})
    return out


def ranks_with_bonus(source, bonus):
    out = {}
    topic = {pid: scores({t: 1 for t in terms(TOPIC_TEXT[source](text), 1)}) for pid, text in text_of.items()}
    for key, correct in sites.items():
        a, b = sentence_scores[key], topic[key[0]]
        # Divide by the best score so a long topic text does not drown out one sentence.
        top_a, top_b = max(a.values()) or 1, max(b.values())
        s = {cid: a[cid] / top_a + bonus * b[cid] / top_b for cid in a}
        out.update({(key, cid): rank_of(cid, s, correct) for cid in correct})
    return out


def report(name, kept, ranks):
    n = len(ranks)
    cells = "".join(f"{sum(r <= k for r in ranks.values()) / n:6.0%}" for k in (1, 5, 10))
    print(f"{name:30}{kept:>10}{cells}  {statistics.median(ranks.values()):>6}")


if __name__ == "__main__":
    print(f"{'':30}{'answers in':>10}\n{'':30}{'shortlist':>10}  top1  top5 top10  median")
    report("no shortlist", "100%", ranks_within({p: set(pool) for p in text_of}))
    for source in TOPIC_TEXT:
        order = topic_order(source)
        for size in SIZES:
            keep = {p: set(o[:size]) for p, o in order.items()}
            r = ranks_within(keep)
            inside = sum(cid in keep[key[0]] for key, cid in r) / len(r)
            report(f"{source}, keep {size}", f"{inside:.0%}", r)

    # Softer version: nothing is removed; papers close to the topic only get a bonus.
    print()
    for source in ("first 200 words", "first 500 words"):
        for bonus in (0.25, 0.5, 1):
            r = ranks_with_bonus(source, bonus)
            report(f"{source}, bonus x{bonus}", "100%", r)
