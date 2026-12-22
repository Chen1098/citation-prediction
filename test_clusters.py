"""Test clustering papers by shared technical terms, then matching each citation only inside the closest clusters."""
import math
from collections import Counter, defaultdict

from test_context import text_of
from test_rare_words import df, pool, rank_of, rarity, sites, words
from test_shortlist import ranks_within, report, sentence_scores


def term_counts(text):
    # Words and two-word phrases ("bin packing"). A term found in one paper links nothing, so drop it.
    w = words(text)
    c = Counter(w) + Counter(" ".join(p) for p in zip(w, w[1:]))
    return {t: n for t, n in c.items() if df[t] > 1}


def vector(text):
    # 1 + log(count): repeating a term matters, but the 50th repeat adds little.
    v = {t: (1 + math.log(n)) * rarity[t] for t, n in term_counts(text).items()}
    size = math.sqrt(sum(x * x for x in v.values())) or 1
    return {t: x / size for t, x in v.items()}


def similarity(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b[t] for t, x in a.items() if t in b)


cands = {cid: vector(t) for cid, t in pool.items()}
citing = {pid: vector(t) for pid, t in text_of.items()}
to_citing = {pid: {cid: similarity(v, c) for cid, c in cands.items()} for pid, v in citing.items()}


def link_shared_terms(max_papers, min_count):
    # The literal idea: any rare term used min_count times in two papers puts them in one cluster.
    parent = {cid: cid for cid in pool}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    users = defaultdict(list)
    for cid, t in pool.items():
        for term, n in term_counts(t).items():
            if n >= min_count and df[term] <= max_papers:
                users[term].append(cid)
    for group in users.values():
        for other in group[1:]:
            parent[root(other)] = root(group[0])
    out = defaultdict(set)
    for cid in pool:
        out[root(cid)].add(cid)
    return list(out.values())


def merge_similar(targets):
    # Repeatedly join the two clusters whose papers are most similar on average; save the result at each target size.
    ids = list(pool)
    members = {i: {cid} for i, cid in enumerate(ids)}
    sim = {i: {j: similarity(cands[ids[i]], cands[ids[j]]) for j in members if j != i} for i in members}
    saved = {}
    while len(members) >= min(targets):
        if len(members) in targets:
            saved[len(members)] = [set(m) for m in members.values()]
        a = max(sim, key=lambda i: max(sim[i].values()))
        b = max(sim[a], key=sim[a].get)
        na, nb = len(members[a]), len(members[b])
        for k in sim:
            if k not in (a, b):
                sim[a][k] = sim[k][a] = (na * sim[a][k] + nb * sim[b][k]) / (na + nb)
                del sim[k][b]
        del sim[a][b], sim[b]
        members[a] |= members.pop(b)
    return saved


def closest(clusters, pid, how_many):
    avg = lambda c: sum(to_citing[pid][cid] for cid in c) / len(c)
    return set().union(*sorted(clusters, key=avg, reverse=True)[:how_many])


def show(name, keep):
    r = ranks_within(keep)
    inside = sum(cid in keep[key[0]] for key, cid in r) / len(r)
    size = sum(map(len, keep.values())) / len(keep)
    report(f"{name} (~{size:.0f})", f"{inside:.0%}", r)


if __name__ == "__main__":
    print("(~n) = average number of papers left to match against")
    print(f"{'':30}{'answers in':>10}  top1  top5 top10  median")
    show("no filter", {p: set(pool) for p in text_of})

    for max_papers, min_count in ((5, 1), (5, 2), (3, 2)):
        c = link_shared_terms(max_papers, min_count)
        sizes = sorted(map(len, c), reverse=True)
        print(f"\nlink if a term in <={max_papers} papers is used {min_count}+ times in both: {len(c)} clusters, largest {sizes[:4]}")

    print()
    for k, c in merge_similar({8, 15, 30, 50}).items():
        print(f"{k} clusters, sizes {sorted(map(len, c), reverse=True)[:12]}")
        for m in (1, 2, 3):
            show(f"  closest {m}", {p: closest(c, p, m) for p in text_of})

    print("\npaper-to-paper similarity, no clusters")
    for n in (20, 30, 50, 80):
        show(f"  closest {n} papers", {p: set(sorted(s, key=s.get, reverse=True)[:n]) for p, s in to_citing.items()})
    for bonus in (0.25, 0.5, 1):
        r = {}
        for key, correct in sites.items():
            a, b = sentence_scores[key], to_citing[key[0]]
            top_a, top_b = max(a.values()) or 1, max(b.values())
            s = {cid: a[cid] / top_a + bonus * b[cid] / top_b for cid in a}
            r.update({(key, cid): rank_of(cid, s, correct) for cid in correct})
        report(f"  keep all, bonus x{bonus}", "100%", r)
