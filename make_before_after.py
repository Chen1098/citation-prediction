"""Build citation_before_after.html: every citation site, with the marker put back (before) and as stored (after)."""
import html
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "citation prediction"
START, END, PLACE = (f"{k}_in_masked_text" for k in ("citing_span_start", "citing_span_end", "citation_placement"))
CONTEXT = 130  # characters of dimmed text shown on each side of the citing sentence

# Full papers whose abstract has no usable heading: (first words, last words) of the abstract.
ABSTRACT_BOUNDS = {
    2755088: ("Thousands of genes have been", "therapeutic targets against gastric cancer."),
    15809662: ("Four methods are recommended", "measure of tissue iron de\ufb01ciency."),
    18532066: ("Cancer cell lines are frequently", "all\ntumour types."),
    18293514: ("The qualification thesis is dedicated", "enterprises are also highlighted."),
    55090464: ("Efficient, fast and accurate", "carboxylate derivatives."),
    27786587: ("This paper provides a theoretical", "for Lagrangian descriptors."),
    13758306: ("Banana (Musa acuminata)", "candidates for genetic breeding in banana."),
    3711884: ("We propose a model where", "process\ninnovation."),
    218510799: ("Both Research and Development", "underinvestment in both these activities."),
    202145773: ("We present the capability", "applications in physics and chemistry."),
}
NO_ABSTRACT = {120568271}  # the stored text starts with the introduction


def load(name):
    with open(DATA / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def esc(s):
    return html.escape(s)


def abstract(cid):
    text = pool[cid]["unmasked_text"]
    if cid in NO_ABSTRACT:
        text = text[:1500] + "..."
    elif cid in ABSTRACT_BOUNDS:
        first, last = ABSTRACT_BOUNDS[cid]
        a = text.index(first)
        text = text[a:text.index(last, a) + len(last)]
    elif not pool[cid]["abstract_only"]:
        # Crash on an unmatched paper: better than showing the wrong text as its abstract.
        text = re.search(r"\b(?:abstract|summary)\b[\s.:\u2014-]*(.*?)\n\s*(?:key\s?words|general terms|jel class|(?:1\s+)?introduction)",
                         text, re.I | re.S).group(1)
    # Rejoin words the PDF split over two lines, then the lines themselves.
    return re.sub(r"\s+", " ", re.sub(r"(?<=\w)-\s*\n\s*(?=[a-z])", "", text)).strip()


def source_note(cid):
    if cid in NO_ABSTRACT:
        return "no abstract in the data, showing the opening text"
    return "" if pool[cid]["abstract_only"] else "abstract cut out of the full paper"


def entry(cid):
    note = source_note(cid)
    note = f' <span class="warn">({note})</span>' if note else ""
    return f"<li><b>{cid}</b>{note}<br>{esc(abstract(cid))}</li>"


def chip(cites):
    # The original marker text is not in the data, so the corpus ids stand in for it.
    out = []
    for split, cid in cites:
        label = str(cid) if cid else "id not given"
        tip = abstract(cid)[:200] + "..." if cid else "Validation: the location is given, the matching paper is not"
        out.append(f'<mark class="{split}" title="{esc(tip)}">[{label}]</mark>')
    return "".join(out)


pool = {d["corpus_id"]: d for d in load("cited_papers.jsonl")}
val = {d["corpus_id"]: d for d in load("splits/val_with_spans.jsonl")}
options, sections = [], []
total = 0

for n, paper in enumerate(load("splits/train.jsonl")):
    pid, text, v = paper["corpus_id"], paper["masked_text"], val[paper["corpus_id"]]
    # Several papers can be cited at one point, so group by placement to show each location once.
    sites = defaultdict(lambda: {"cites": [], "spans": set()})
    for split, rec in (("train", paper), ("val", v)):
        for c in rec["citations"]:
            site = sites[c[PLACE]]
            site["cites"].append((split, c.get("cited_paper_corpus_id")))
            site["spans"].add((c[START], c[END]))
    total += len(sites)

    cards, full, last = [], [], 0
    for i, (p, site) in enumerate(sorted(sites.items()), 1):
        s, e = min(x[0] for x in site["spans"]), max(x[1] for x in site["spans"])
        lead, tail = text[max(0, s - CONTEXT):s], text[e:e + CONTEXT]
        marker = chip(site["cites"])
        before = f"<i>{esc(lead)}</i>{esc(text[s:p])}{marker}{esc(text[p:e])}<i>{esc(tail)}</i>"
        after = f"<i>{esc(lead)}</i>{esc(text[s:e])}<i>{esc(tail)}</i>"
        splits = " ".join(sorted({x[0] for x in site["cites"]}))
        empty = ' <b class="warn">empty span: start = end</b>' if s == e else ""
        refs = "".join(entry(c) for _, c in site["cites"] if c)
        refs = f'<details class="abs"><summary>Abstracts of cited papers</summary><ul>{refs}</ul></details>' if refs else ""
        cards.append(
            f'<article class="card" data-s="{splits}"><header>#{i} <span>{splits.replace(" ", " + ")}</span>'
            f"<code>start {s} | placement {p} | end {e}</code>{empty}</header>"
            f'<div class="two"><p class="b">{before}</p><p class="a">{after}</p></div>{refs}</article>')
        full.append(esc(text[last:p]) + marker)
        last = p
    full.append(esc(text[last:]))

    title = re.sub(r"\s+", " ", text).strip()[:70]
    options.append(f'<option value="{n}">{pid}: {esc(title)}... ({len(sites)} locations)</option>')
    cand = "".join(map(entry, v["cited_paper_corpus_ids"]))
    sections.append(
        f'<section id="p{n}"><details class="cand"><summary>Validation answers: {len(v["cited_paper_corpus_ids"])} papers, '
        f'not matched to locations</summary><ul>{cand}</ul></details><div class="pairs">{"".join(cards)}</div>'
        f'<div class="full two"><p class="b">{"".join(full)}</p><p class="a">{esc(text)}</p></div></section>')

CSS = """
*{box-sizing:border-box}body{margin:0;font:15px/1.6 system-ui,sans-serif;color:#1d2529;background:#f3f5f6}
.top{position:sticky;top:0;background:#fff;border-bottom:1px solid #cbd3d7;padding:12px 24px;z-index:1}
.top>*{max-width:1400px;margin-inline:auto}h1{font-size:19px;margin:0 auto 6px}.bar{display:flex;gap:10px;flex-wrap:wrap}
select{font:inherit;padding:5px;max-width:100%}.heads{font-weight:600;margin-top:10px}
main{max-width:1448px;margin:auto;padding:16px 24px}section{display:none}section.on{display:block}
.two{display:grid;grid-template-columns:1fr 1fr;gap:20px}.two p{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;min-width:0}
.card,.cand,.full{background:#fff;border:1px solid #d5dcdf;border-radius:6px;padding:12px 16px;margin-bottom:12px}
.card header{display:flex;gap:14px;flex-wrap:wrap;font-weight:600;margin-bottom:8px}code{font-weight:400;color:#526067}
i{font-style:normal;color:#7a868c}mark{padding:1px 3px;border-radius:3px;font-weight:600;color:#1d2529}
mark.train{background:#ffd666}mark.val{background:#9fd8f5}.warn{color:#a33a12}
details{font-size:14px;margin-top:8px}li{margin:8px 0;max-width:110ch}.cand{margin-top:0}summary{cursor:pointer}.full{display:none}
body.whole .pairs{display:none}body.whole .full{display:grid}
@media(max-width:700px){.two{grid-template-columns:1fr}.heads{display:none}.b::before,.a::before{display:block;font-weight:600}.b::before{content:"Before"}.a::before{content:"After"}.card .a{border-top:1px solid #d5dcdf;padding-top:8px}}
"""
JS = """
const $=id=>document.getElementById(id);
function draw(){
  document.querySelectorAll('section').forEach(s=>s.classList.toggle('on',s.id==='p'+$('paper').value));
  document.body.classList.toggle('whole',$('view').value==='whole');
  document.querySelectorAll('.card').forEach(c=>c.hidden=$('split').value!=='all'&&!c.dataset.s.split(' ').includes($('split').value));
  $('split').disabled=$('view').value==='whole';
}
$('open').onchange=e=>document.querySelectorAll('.abs').forEach(d=>d.open=e.target.checked);
document.querySelectorAll('select').forEach(s=>s.onchange=()=>{draw();scrollTo(0,0)});draw();
"""
page = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Citations before and after masking</title><style>{CSS}</style><body>
<div class="top"><h1>Citations before and after masking</h1><div class="bar">
<select id="paper" aria-label="Paper">{"".join(options)}</select>
<select id="view" aria-label="View"><option value="pairs">One location at a time</option><option value="whole">Whole paper</option></select>
<select id="split" aria-label="Split"><option value="all">Train and validation</option><option value="train">Train only</option><option value="val">Validation only</option></select>
<label><input type="checkbox" id="open"> Open all abstracts</label>
<span><mark class="train">[train id]</mark> <mark class="val">[validation]</mark></span></div>
<div class="two heads"><span>Before (rebuilt: marker put back at placement)</span><span>After (exact masked_text)</span></div></div>
<main>{"".join(sections)}</main><script>{JS}</script></body></html>"""
(ROOT / "citation_before_after.html").write_text(page, encoding="utf-8")
print(f"{len(sections)} papers, {total} citation locations")
