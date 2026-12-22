"""Test weighting rare words by part of speech, and matching on dictionary forms (concentrations -> concentration)."""
import math
import re
import statistics
import unicodedata
from collections import Counter

import spacy

from test_rare_words import citing_sentence, pool, rank_of, sites, train, words

nlp = spacy.load("en_core_web_sm", exclude=["ner", "parser"])

WEIGHTS = {
    "all words": None,
    "nouns only": {"NOUN": 1, "PROPN": 1},
    "nouns + adjectives": {"NOUN": 1, "PROPN": 1, "ADJ": 1},
    "noun 1, adj 0.5, verb 0.5": {"NOUN": 1, "PROPN": 1, "ADJ": 0.5, "VERB": 0.5},
    "noun 1, adj 1, verb 0.5": {"NOUN": 1, "PROPN": 1, "ADJ": 1, "VERB": 0.5},
    "same + numbers 1": {"NOUN": 1, "PROPN": 1, "ADJ": 1, "VERB": 0.5, "NUM": 1},
}


def clean(text):
    # Same repairs as words(), but keep case and punctuation because the tagger relies on them.
    text = re.sub(r"-\s*\n\s*", "", unicodedata.normalize("NFKC", text))
    return re.sub(r"\s+", " ", text)


def tag(texts):
    # For each text: (word, dictionary form, part of speech), split into words exactly as in the earlier tests.
    for doc in nlp.pipe(map(clean, texts), batch_size=16):
        out = []
        for tok in doc:
            parts = words(tok.text)
            lemma = words(tok.lemma_)
            for w in parts:
                out.append((w, lemma[0] if len(parts) == len(lemma) == 1 else w, tok.pos_))
        yield out


pool_tags = dict(zip(pool, tag(pool.values())))
paper_tags = list(tag(p["masked_text"] for p in train))
query_text = {(p["corpus_id"], c["citation_placement_in_masked_text"]): citing_sentence(p["masked_text"], c)
              for p in train for c in p["citations"]}
query_tags = dict(zip(query_text, tag(query_text.values())))


def scores_for(form, weights, queries=query_tags):
    # form 0 = the word as written, 1 = dictionary form. Returns every candidate's score at every location.
    papers = {cid: {t[form] for t in tags} for cid, tags in pool_tags.items()}
    df = Counter(t for s in papers.values() for t in s)
    df.update(t for tags in paper_tags for t in {x[form] for x in tags})
    n_docs = len(pool) + len(train)
    out = {}
    for key, tags in queries.items():
        q = {}
        for t in tags:
            q[t[form]] = max(q.get(t[form], 0), 1 if weights is None else weights.get(t[2], 0))
        out[key] = {cid: sum(w * math.log(n_docs / df[t]) for t, w in q.items() if t in p) / math.sqrt(max(len(p), 1))
                    for cid, p in papers.items()}
    return out


def ranks_from(scores, keep=None):
    # keep limits each citing paper to some candidates; an answer outside it gets the worst rank.
    out = {}
    for key, correct in sites.items():
        s = {cid: x for cid, x in scores[key].items() if keep is None or cid in keep[key[0]]}
        out.update({(key, cid): rank_of(cid, s, correct) if cid in s else len(pool) for cid in correct})
    return out


def ranks_for(form, weights, keep=None):
    return ranks_from(scores_for(form, weights), keep)


if __name__ == "__main__":
    base = ranks_for(0, None)
    n = len(base)
    print(f"{'':43}top1  top5 top10  median  top5 gained/lost")
    for form, label in enumerate(("as written", "dictionary form")):
        for name, weights in WEIGHTS.items():
            r = ranks_for(form, weights)
            cells = "".join(f"{sum(x <= k for x in r.values()) / n:6.0%}" for k in (1, 5, 10))
            gained = sum(r[c] <= 5 < base[c] for c in r)
            lost = sum(base[c] <= 5 < r[c] for c in r)
            print(f"{label + ': ' + name:41}{cells}  {statistics.median(r.values()):>6}  +{gained} / -{lost}")
