# Citation prediction

Given a paper with its citations removed, find what it cites. There are 8 citing papers and 243 candidate papers.

- **Task 1, locations known:** for each citation location, rank the candidate papers.
- **Task 2, locations unknown:** for every sentence, list the papers it cites (often none) and the passages in them that match.

**Where it stands:** Task 1 narrows the search well. Task 2 finds many of the right papers but is weak at deciding which sentence cites them.

## Results

**Task 1, validation (59 locations, 47 cited papers).** Validation does not say which paper belongs to which location, so each citing paper gets one ranked list, built from its best rank at any location. Papers already known to be cited from train are removed from the list.

| Cited papers found in the | top 5 | top 10 | top 20 |
|---|---|---|---|
| Embedding (final) | 53% | **72%** | 94% |
| Rare-word matching (baseline) | 47% | 68% | 91% |
| Random | 2% | 5% | 9% |

The gap to the baseline is small: in the top 10, embeddings gain 7 papers and lose 5.

On train, where each location's answer is known, the correct paper is ranked first for 29% of citations, in the top 5 for 62%, and in the top 10 for 77%.

**Task 2, all 1,522 sentences.**

| Measure | Result |
|---|---|
| Validation: citing sentences found | 18 of 58 (31%) |
| Validation: cited papers found | 28 of 47 (60%) |
| Predicted papers that the article does cite | 103 of 122 (84%) |
| Sentences given a citation that do have one | 46 of 137 (34%) |
| Train: sentence and paper both right, share of true pairs found | 32 of 184 (**17%**) |

The last row is the strictest measure. It can only be computed on train.

## Method

1. Take the citing sentence (Task 1), or split the paper into sentences (Task 2).
2. Embed sentences and candidate papers with `bge-small-en-v1.5`. The model reads only the start of a long text, so full papers are represented by roughly their title and abstract.
3. Rank candidates by cosine similarity.
4. Task 2 only: keep every pair scoring at least 0.82 and leave other sentences empty. For each kept pair, return the two sentences of the cited paper closest to the citing sentence.

## What I tried

| Idea | Outcome on train |
|---|---|
| Match shared words, weighted by rarity | Good baseline once scores are adjusted for paper length: top 5 went from 21% to 53% |
| Weight by part of speech and merge word forms | Small gain: top 5 58% |
| Use more context than the citing sentence | No gain; whole paragraphs were worse |
| Shortlist by topic, clusters, or each paper's top 40 words | Up to about 80% fewer comparisons, no clear accuracy gain, some answers lost. Useful for a much larger pool |
| Add rare-word scores to embeddings, or filter one with the other | No better than embeddings alone |
| One-to-one assignment (Hungarian) for Task 2 | No gain: 21% of cited papers are cited in several places, and some sentences cite several papers |
| Learn which sentences need a citation | 19% of pairs right, against 16% with embeddings alone. Both figures assume the number of citations is known, so this is not in the final method |

## Limitations

- **Choosing the sentence is the main weakness in Task 2.** Similarity shows that two texts share a topic, not that the sentence relies on the paper. Best scores of citing and non-citing sentences overlap heavily (medians 0.76 and 0.70).
- Some sentences get too many papers (up to 16), because every pair above the cutoff is kept.
- Passages are unscored, because the data has no passage labels. Most candidates are abstracts only, so the passage actually cited may be missing.
- Settings were chosen on train, over many experiments and only 8 papers, so train figures are likely optimistic. Validation comes from the same 8 papers and does not test new topics.
- While scoring and tuning on train, papers and sentences known to be cited from validation were not counted as errors. Validation labels were used in that limited way.
- Four candidate records have no text and can never be matched.

## Next steps

1. Have a language model read each sentence with its top candidates and decide whether it cites them. Not tested yet.
2. Limit the number of papers per sentence.
3. Test on papers outside these 8.

## Run it

Python 3.12. The first run downloads the embedding model.

```
pip install -r requirements.txt
python predict.py task1
python predict.py task2
```

Task 2 takes about one to two minutes on a laptop CPU. 
**The data is not in this repository**, because it was provided to me and includes full paper texts. Put it here before running:

```
citation prediction/
  cited_papers.jsonl
  splits/train.jsonl
  splits/val_with_spans.jsonl
```

## Files

| File | Contents |
|---|---|
| `task1_predictions.jsonl` | Top 10 papers with scores for each validation location |
| `task2_predictions.jsonl` | Every sentence with its cited papers, scores and passages; an empty list means no citation |
| `predict.py` | Final method for both tasks |
| `find_passages.py`, `test_context.py`, `test_rare_words.py` | Used by `predict.py` |
| `evaluate.py` | Task 1 comparison with the baseline |
| `test_*.py` (others) | The experiments above |
| `make_before_after.py` | Builds a page showing each citation location before and after removal |
| `make_top_words_page.py` | Builds a page showing how the rare-word shortlist picks candidates |
