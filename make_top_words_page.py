"""Build top_words_matching.html: how each paper's top 40 words pick candidates, and how each citing sentence ranks them."""
import html
import math
import re
from collections import Counter
from pathlib import Path

from test_clusters import similarity
from test_context import context, locate, pieces, text_of
from test_rare_words import df, n_words, pool, pool_terms, rarity, sites, words
from test_shortlist import ranks_within, sentence_scores
from test_top_words import top_words

N, PICK = 40, "rarest x count"
SHOWN = 10  # candidates listed per sentence


def esc(s):
    return html.escape(s)


def opening(cid):
    text = re.sub(r"\s+", " ", re.sub(r"-\s*\n\s*", "", pool[cid])).strip()
    return esc(text[:230]) + ("..." if len(text) > 230 else "") if text else "(no text in the data)"


def bar(score, best):
    return f'<td class="n"><b>{score:.2f}</b><span class="bar"><span style="width:{100 * score / best if best else 0:.0f}%"></span></span></td>'


def shared(terms, value):
    return "".join(f'<span class="w">{esc(t)} <small>{value(t):.1f}</small></span>'
                   for t in sorted(terms, key=lambda t: (-value(t), t)))


cand_top = {cid: top_words(t, PICK, N) for cid, t in pool.items()}
citing_top = {pid: top_words(t, PICK, N) for pid, t in text_of.items()}
sims = {pid: {cid: similarity(v, cand_top[cid]) for cid in pool} for pid, v in citing_top.items()}
keep = {pid: {cid for cid, s in m.items() if s > 0} for pid, m in sims.items()}
ranks = ranks_within(keep)

options, sections = [], []
for n, (pid, text) in enumerate(text_of.items()):
    keys = sorted(k for k in sites if k[0] == pid)
    answers = set().union(*(sites[k] for k in keys))
    mine = [c for c in ranks if c[0][0] == pid]
    order = sorted(keep[pid], key=sims[pid].get, reverse=True)
    best = sims[pid][order[0]]
    count = Counter(words(text))

    chips = "".join(
        f'<button data-w="{esc(t)}" title="in {df[t]} of 251 papers, used {count[t]} times here">{esc(t)} '
        f"<small>{rarity[t]:.1f} &times; {1 + math.log(count[t]):.1f}</small></button>"
        for t in sorted(citing_top[pid], key=lambda t: -rarity[t] * (1 + math.log(count[t]))))

    rows = ""
    for i, cid in enumerate(order, 1):
        common = citing_top[pid].keys() & cand_top[cid].keys()
        yes = cid in answers
        rows += (f'<tr class="{"yes" if yes else ""}" data-w=" {esc(" ".join(common))} "><td class="n">{i}</td>{bar(sims[pid][cid], best)}'
                 f'<td>{shared(common, rarity.get)}</td><td><b>{cid}</b>{" <em>cited (train)</em>" if yes else ""}<br>{opening(cid)}</td></tr>')
    lost = "".join(f"<li><b>{cid}</b> {opening(cid)}</li>" for cid in sorted(answers - keep[pid]))
    lost = f'<details class="box"><summary>{len(answers - keep[pid])} cited papers were filtered out: no shared top word</summary><ul>{lost}</ul></details>' if lost else ""

    cards = ""
    for k in keys:
        a, b = pieces[pid, "sentence"][locate(k, "sentence")]
        q, s = context(k, "sentence", {0: 1}), sentence_scores[k]
        ranked = sorted(keep[pid], key=lambda c: (-s[c], c))
        top = s[ranked[0]]
        body = ""
        for i, cid in enumerate(ranked, 1):
            yes = cid in sites[k]
            if i > SHOWN and not yes:
                continue
            common = {t for t in q if t in pool_terms[cid]}
            # Words such as "the" score almost nothing; hide them so the useful ones are readable.
            body += (f'<tr class="{"yes" if yes else ""}"><td class="n">{i}</td>{bar(s[cid], top)}<td>{shared({t for t in common if rarity[t] >= 1}, rarity.get)}'
                     f'</td><td><b>{cid}</b>{" <em>cited here</em>" if yes else ""}<br>{opening(cid)}</td></tr>')
        result = ", ".join(f"rank {ranks[k, c]}" if c in keep[pid] else "filtered out" for c in sorted(sites[k], key=lambda c: ranks[k, c]))
        good = min(ranks[k, c] for c in sites[k]) <= 5
        cards += (f'<details class="box cite"><summary><span class="{"good" if good else "bad"}">{result}</span> {esc(" ".join(text[a:b].split()))}</summary>'
                  f'<div class="scroll"><table><tr><th>#</th><th>Score</th><th>Shared words</th><th>Candidate</th></tr>{body}</table></div></details>')

    options.append(f'<option value="{n}">{pid}: {esc(" ".join(text.split())[:80])}...</option>')
    inside = sum(c in keep[pid] for _, c in mine)
    top5 = sum(ranks[c] <= 5 for c in mine)
    sections.append(f'''<section data-n="{n}"><p class="sum"><b>{len(order)}</b> of {len(pool)} candidates kept.
<b>{inside}</b> of {len(mine)} train citations still findable, <b>{top5}</b> in the top 5.</p>
<div class="step1"><div class="box"><h2>This paper's top {N} words</h2><p class="hint">rarity &times; use in this paper. Click a word to see only the candidates sharing it.</p><div class="chips">{chips}</div></div>
{lost}<div class="box scroll"><table><tr><th>#</th><th>Score</th><th>Shared top words</th><th>Candidate</th></tr>{rows}</table></div></div>
<div class="step2">{cards}</div></section>''')

CSS = """
*{box-sizing:border-box}body{margin:0;font:15px/1.55 system-ui,sans-serif;color:#1d2529;background:#f3f5f6}
.top{position:sticky;top:0;z-index:1;background:#fff;border-bottom:1px solid #cbd3d7;padding:12px 24px}
.top>*,main{max-width:1300px;margin-inline:auto}h1{font-size:19px;margin:0 auto 8px}h2{font-size:16px;margin:0}
.bar2{display:flex;gap:10px;flex-wrap:wrap}select{font:inherit;padding:5px;max-width:100%}main{padding:14px 24px}
section,.step2,.two .step1{display:none}section.on,.two .step2{display:block}.sum{margin:0 0 12px}
.box{background:#fff;border:1px solid #d5dcdf;border-radius:6px;padding:12px 16px;margin-bottom:12px}.scroll{overflow-x:auto}
.hint{margin:2px 0 8px;color:#526067}small{color:#526067}.chips{display:flex;flex-wrap:wrap;gap:6px}
button{font:inherit;padding:2px 8px;border:1px solid #b9c4c9;border-radius:4px;background:#fff;cursor:pointer}button.on{background:#1f5f7a;color:#fff}button.on small{color:#fff}
table{border-collapse:collapse;width:100%;min-width:480px}th{text-align:left}td,th{padding:8px 10px;vertical-align:top;border-bottom:1px solid #e4e9eb}
td:nth-child(3){width:36%}.n{font-variant-numeric:tabular-nums;white-space:nowrap}
.bar{display:block;width:80px;height:6px;background:#e4e9eb;margin-top:4px}.bar span{display:block;height:100%;background:#1f5f7a}
.w{display:inline-block;margin:0 10px 2px 0}.yes{background:#fff3cc}em{font-style:normal;font-weight:600;color:#7a4b00}
summary{cursor:pointer}.good,.bad{font-weight:600;margin-right:6px}.good{color:#1b6b3a}.bad{color:#a33a12}tr[hidden]{display:none}
"""
JS = """
const $=id=>document.getElementById(id);let word='';
function draw(){
  document.querySelectorAll('section').forEach(s=>s.classList.toggle('on',s.dataset.n===$('paper').value));
  document.body.classList.toggle('two',$('view').value==='2');
  document.querySelectorAll('.chips button').forEach(b=>b.classList.toggle('on',b.dataset.w===word));
  document.querySelectorAll('.step1 tr[data-w]').forEach(r=>r.hidden=!!word&&!r.dataset.w.includes(' '+word+' '));
}
document.querySelectorAll('.chips button').forEach(b=>b.onclick=()=>{word=word===b.dataset.w?'':b.dataset.w;draw()});
document.querySelectorAll('select').forEach(s=>s.onchange=()=>{word='';draw();scrollTo(0,0)});draw();
"""
page = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Matching papers on their top {N} words</title><style>{CSS}</style><body>
<div class="top"><h1>Matching papers on their top {N} words</h1><div class="bar2">
<select id="paper" aria-label="Paper">{"".join(options)}</select>
<select id="view" aria-label="Step"><option value="1">Step 1: pick candidate papers</option><option value="2">Step 2: rank them for each citing sentence</option></select></div></div>
<main>{"".join(sections)}</main><script>{JS}</script></body></html>"""
Path(__file__).with_name("top_words_matching.html").write_text(page, encoding="utf-8")

n = len(ranks)
print(f"kept {sum(map(len, keep.values())) / len(keep):.1f} on average, answers inside {sum(c in keep[k[0]] for k, c in ranks) / n:.0%}, "
      + ", ".join(f"top{j} {sum(r <= j for r in ranks.values()) / n:.0%}" for j in (1, 5, 10)))
