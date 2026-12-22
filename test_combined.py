"""Test clustering and part-of-speech weighting together. Run with the environment that has spaCy."""
import statistics

from test_clusters import closest, merge_similar
from test_context import text_of
from test_pos import WEIGHTS, ranks_for

N_CLUSTERS = 15
# (form, weights): form 1 matches on dictionary forms.
SCORING = {"plain": (0, None), "part of speech": (1, WEIGHTS["noun 1, adj 1, verb 0.5"])}

clusters = merge_similar({N_CLUSTERS})[N_CLUSTERS]
KEEP = {"all papers": None}
for m in (1, 2):
    KEEP[f"closest {m} of {N_CLUSTERS}"] = {p: closest(clusters, p, m) for p in text_of}

results = {(k, s): ranks_for(*SCORING[s], KEEP[k]) for k in KEEP for s in SCORING}

if __name__ == "__main__":
    base = results["all papers", "plain"]
    n = len(base)
    print(f"{n} train citations\n{'':34}top1  top5 top10 top20  median  top5 gained/lost")
    for (k, s), r in results.items():
        cells = "".join(f"{sum(x <= j for x in r.values()) / n:6.0%}" for j in (1, 5, 10, 20))
        gained = sum(r[c] <= 5 < base[c] for c in r)
        lost = sum(base[c] <= 5 < r[c] for c in r)
        print(f"{k + ', ' + s:32}{cells}  {statistics.median(r.values()):>6}  +{gained} / -{lost}")

    print("\nanswers in the top 5, by citing paper: plain -> combined")
    for name in list(KEEP)[1:]:
        print(name)
        for p in text_of:
            mine = [c for c in base if c[0][0] == p]
            a, b = (sum(r[c] <= 5 for c in mine) for r in (base, results[name, "part of speech"]))
            print(f"  {p:<10} {a:>2} -> {b:>2} of {len(mine)}")
