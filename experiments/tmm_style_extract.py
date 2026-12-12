#!/usr/bin/env python3
"""Extract figure/table inventory and section structure from the TMM reference set.

Output is one JSON record per paper so the style guide can be built from counted
evidence rather than from impressions.
"""
from __future__ import annotations
import json, re, subprocess, sys
from pathlib import Path

ROOT = Path.home() / 'kcodes/iareid'
CANDS = sorted((ROOT/'refs/tmm').glob('*.pdf')) + [
    ROOT/'refs/pdfs/faim2025.pdf', ROOT/'refs/pdfs/made2024.pdf']
print("candidate files:", len(CANDS), [c.name for c in CANDS if not c.exists()] or "all exist")

FIG = re.compile(r'\bFig(?:ure)?\.?\s*(\d+)[:.]?\s*([A-Z][^\n]{10,220})')
TAB = re.compile(r'\b(?:TABLE|Table)\s+([IVX]+|\d+)\s*[:.]?\s+([A-Z][^\n]{5,200})')
SEC = re.compile(r'^\s*(?:[IVX]+\.|\d+\.?)\s+([A-Z][A-Za-z \-/&]{3,60})$', re.M)

out = []
for pdf in CANDS:
    if not pdf.exists(): continue
    txt = subprocess.run(['pdftotext', '-layout', pdf, '-'],
                         capture_output=True, text=True).stdout
    if len(txt) < 5000: continue
    # figures: keep the first caption seen per number
    figs, tabs = {}, {}
    for m in FIG.finditer(txt):
        n = int(m.group(1)); cap = re.sub(r'\s+', ' ', m.group(2)).strip()
        if n not in figs and len(cap) > 15: figs[n] = cap[:180]
    for m in TAB.finditer(txt):
        n = m.group(1); cap = re.sub(r'\s+', ' ', m.group(2)).strip()
        if n not in tabs and len(cap) > 8: tabs[n] = cap[:180]
    heads = [re.sub(r'\s+',' ',h).strip() for h in SEC.findall(txt)]
    # sentence stats on the first 4000 characters (abstract + intro opening)
    head_txt = txt[:6000]
    sents = [s for s in re.split(r'(?<=[.!?])\s+', head_txt) if 30 < len(s) < 400]
    words = [len(s.split()) for s in sents] or [0]
    out.append({
        'file': pdf.name,
        'n_figures': len(figs), 'n_tables': len(tabs),
        'figures': {str(k): figs[k] for k in sorted(figs)[:12]},
        'tables': {str(k): tabs[k] for k in sorted(tabs, key=lambda x: str(x))[:12]},
        'sections': heads[:20],
        'mean_sentence_words': round(sum(words)/len(words), 1),
        'max_sentence_words': max(words),
        'chars': len(txt),
    })
    print("%-22s figs %2d  tabs %2d  sents %.1f w  chars %d" %
          (pdf.stem, len(figs), len(tabs), sum(words)/len(words), len(txt)))

Path(ROOT/'docs/tmm_style_raw.json').write_text(json.dumps(out, indent=1))
print("\nwrote docs/tmm_style_raw.json with", len(out), "papers")
