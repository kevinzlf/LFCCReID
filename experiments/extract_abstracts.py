import re, subprocess, json, glob
from pathlib import Path

pdfs = sorted(glob.glob('refs/tmm/*.pdf')) + sorted(glob.glob('refs/pdfs/*.pdf'))
out = []
for pdf in pdfs:
    txt = subprocess.run(['pdftotext','-layout',pdf,'-'],capture_output=True,text=True).stdout
    if len(txt) < 4000: continue
    # abstract = text between an "Abstract" marker and the next section marker
    m = re.search(r'\bA\s?B\s?S\s?T\s?R\s?A\s?C\s?T\b|\bAbstract\b[\.\u2014\-:]?', txt)
    if not m:
        m = re.search(r'\bABSTRACT\b', txt, re.I)
    if not m:
        out.append({'file':Path(pdf).stem,'abs':None}); continue
    seg = txt[m.end():m.end()+3000]
    # cut at the first following section header or index terms
    cut = re.search(r'\n\s*(?:I\.\s+[A-Z]|Index Terms|CCS Concepts|1\.\s+Introduction|I N D E X|Keywords)', seg)
    if cut: seg = seg[:cut.start()]
    seg = re.sub(r'\s+',' ',seg).strip()
    seg = re.sub(r'^(?:[\.\u2014\-:]\s*)+','',seg)
    out.append({'file':Path(pdf).stem,'abs':seg if len(seg)>200 else None})
json.dump(out, open('docs/abstracts_raw.json','w'), indent=1)
ok=[o for o in out if o['abs']]
print(f"{len(ok)}/{len(out)} abstracts extracted")
for o in ok[:40]: print(f"  {o['file'][:22]:24s} {len(o['abs'].split()):4d} words")
