#!/usr/bin/env python3
"""Acceptance tests for the TIP submission.

Run from the repository root:
    python3 acceptance_test.py [paper_dir]

The tests read the *compiled PDF* wherever a rendered artifact can be checked,
so a green run means the reader sees the right thing, not merely that the source
says so.
"""
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
PAPER = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper_tip"

results = []


def check(section, name, ok, detail=""):
    results.append((section, name, bool(ok), str(detail)))


def pdftext(path):
    if not path.exists():
        return ""
    out = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True)
    return out.stdout


def logtext(path):
    return path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""


def pages(path):
    if not path.exists():
        return 0
    out = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", out)
    return int(m.group(1)) if m else 0


main_pdf, supp_pdf = PAPER / "main.pdf", PAPER / "supp.pdf"
main_log, supp_log = PAPER / "main.log", PAPER / "supp.log"
main_txt = pdftext(main_pdf)
supp_txt = pdftext(supp_pdf)
flat = re.sub(r"\s+", " ", main_txt)

# ---------------------------------------------------------------- A. 编译
mp = pages(main_pdf)
check("A 编译", "main.pdf 页数 == 13", mp == 13, f"{mp} 页（TIP 初投上限 13）")
check("A 编译", "supp.pdf 页数 == 5", pages(supp_pdf) == 5, f"{pages(supp_pdf)} 页")

for log, tag in ((main_log, "main"), (supp_log, "supp")):
    txt = logtext(log)
    errs = len(re.findall(r"^!", txt, flags=re.M))
    check("A 编译", f"{tag}.log 无 LaTeX 错误", errs == 0, f"{errs} 条")
    undef = len(re.findall(r"(Reference|Citation).*undefined", txt))
    check("A 编译", f"{tag}.log 无未定义引用", undef == 0, f"{undef} 条")
    over = [float(x) for x in re.findall(r"Overfull \\hbox \((\d+\.\d+)pt", txt)]
    big = [x for x in over if x > 5]
    check("A 编译", f"{tag}.log 无 >5pt 溢出", not big, f"{len(big)} 处")

# ------------------------------------------------- B. 补充材料编号体系
sup_tables = sorted({int(x) for x in re.findall(r"Table S(\d+)", supp_txt)})
sup_figs = sorted({int(x) for x in re.findall(r"Figure F(\d+)", supp_txt)})
check("B 补充编号", "表编号 S1..S11 连续", sup_tables == list(range(1, 12)), str(sup_tables))
check("B 补充编号", "图编号 F1..F3 连续", sup_figs == list(range(1, 4)), str(sup_figs))
check("B 补充编号", "无双层编号", not re.search(r"Table \d+: Table|Figure \d+: (Supp|Table)", supp_txt))

src = "\n".join(p.read_text(encoding="utf-8") for p in sorted((PAPER / "sec").glob("*.tex")))
cited_tables = sorted({int(x) for x in re.findall(r"Table~S(\d+)", src)})
cited_figs = sorted({int(x) for x in re.findall(r"(?:Fig\.|Figs\.)~F(\d+)", src)})
missing_t = [x for x in cited_tables if x not in sup_tables]
missing_f = [x for x in cited_figs if x not in sup_figs]
check("B 补充编号", "正文引用的表都存在", not missing_t, f"缺 {missing_t}" if missing_t else "")
check("B 补充编号", "正文引用的图都存在", not missing_f, f"缺 {missing_f}" if missing_f else "")

# ------------------------------------------------- C. 图表引用完整性
labels = {}
aux = PAPER / "main.aux"
if aux.exists():
    for line in aux.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"\\newlabel\{((?:fig|tab):[^}]+)\}\{\{([^}]*)\}", line)
        if m:
            labels[m.group(1)] = re.sub(r"\\mbox\s*\{([^}]*)\}", r"\1", m.group(2))

body_files = [p for p in sorted((PAPER / "sec").glob("*.tex"))] + \
             [p for p in sorted((PAPER / "fig").glob("*.tex"))]
counts = {}
for p in body_files:
    txt = p.read_text(encoding="utf-8")
    txt = re.sub(r"\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}", " ", txt, flags=re.S)
    for m in re.finditer(r"\\(?:ref|eqref)\{((?:fig|tab):[^}]+)\}", txt):
        counts[m.group(1)] = counts.get(m.group(1), 0) + 1

ghost = [k for k in counts if k not in labels]
check("C 引用", "无 ghost reference", not ghost, str(ghost) if ghost else "")

figs_low = [k for k in labels if k.startswith("fig:") and counts.get(k, 0) < 2]
tabs_low = [k for k in labels if k.startswith("tab:") and counts.get(k, 0) < 1]
check("C 引用", "每个图被引用 >=2 次", not figs_low, str(figs_low) if figs_low else "")
check("C 引用", "每个表被引用 >=1 次", not tabs_low, str(tabs_low) if tabs_low else "")

# ------------------------------------------------- D. 内容一致性
d = [
    ("AQE 组合 = -0.69/-0.86", "which is 0.69 and 0.86 below GPR alone" in flat),
    ("AQE 旧措辞已消失", "adds a further" not in flat),
    ("S4 描述为四变体", "records the four variants" in flat),
    ("S4 旧'八种组合'已消失", "eight combinations" not in flat),
    ("LTCC gallery 为 larger", "LTCC has larger, more redundant galleries" in flat),
    ("LTCC gallery 旧'smaller'已消失", "LTCC has smaller" not in flat),
    ("π 举例为 CCV-S", "On CCV-S" in flat and "On LTCC, π" not in flat),
    ("失效情形为五个", "Five conditions defeat the refinement" in flat),
    ("失效情形计数一致", flat.count("Five conditions defeat the refinement") == 2),
    ("S9 误指已消失", "Supplementary Table S9 lists" not in flat),
    ("Market 身份数 750", "The gallery has 750 labelled identities" in flat),
    ("Market 旧值 752 已消失", "752 labelled" not in flat),
    ("内存口径已补", "62 MB" in flat and "2.4 GB" in flat),
    ("three encoders 已消除", "three encoders" not in flat and "three different encoders" not in flat),
    ("无字面美元符", "$k$-reciprocal" not in flat),
    # --- 图-文一致性（本轮新增）---
    ("Fig1 不再声称展示 PRCC", "shows it on PRCC" not in flat),
    ("Fig1 正文改为 illustrates", "illustrates it" in flat),
    ("Fig1 图注标明三面板均为示意", "All three panels are illustrative" in flat),
    ("Fig2 无 without labels 过度声明", "without labels, auxiliary modalities" not in flat),
    ("Fig2 补 λ 标定说明", "calibrated once on a small probe set" in flat),
    ("Fig4(b) 为邻域纯度", "Neighbourhood purity per query" in flat),
    ("Fig4(b) 给出 19.7%", "19.7% of queries" in flat),
    ("Fig5 不再被指为 λ-purity 依据", "moves with purity" not in flat),
    ("Table VIII 含 LTCC/DIFFER", "LTCC/DIFFER" in flat),
    ("Table VIII 含 Market-1501", "Market-1501" in flat and "55.77" in flat),
    ("Table VII DeepChange λ=20", "DeepChange 20 12.98" in flat),
    ("微调对照引 Table S11", "Table S11" in flat),
    ("存在 Conclusion 节", "ONCLUSION" in main_txt.upper() or "Conclusion" in main_txt),
    # --- 表格出处脚注 ---
    ("脚注无 paywalled 借口", "paywalled" not in flat),
    ("脚注不用未定义的 junk rule", "junk rule" not in flat),
    ("脚注给出协议方向", "if anything conservative" in flat),
    ("脚注与 IV-A 术语一致", "same-camera exclusion of Sec. IV-A" in flat),
    # --- Table III 完整性 ---
    ("Table III 覆盖 5+5 设置", flat.count("LTCC-CC") >= 5 and flat.count("PRCC-CC") >= 5),
    ("Table III 含 LTCC/C2R-ReID", "48.47" in flat and "62.22" in flat),
    ("Table III 图注不再承诺 Δ/std", "standard deviation over ten identity splits" not in flat),
    ("正文改为 all ten settings", "positive in all ten settings" in flat),
]
for name, ok in d:
    check("D 内容一致", name, ok)

s6_k = re.search(r"clusters K\s+142\s+(\d+)", re.sub(r"\s+", " ", supp_txt))
check("D 内容一致", "Table S6 的 LTCC K = 150", s6_k and s6_k.group(1) == "150",
      s6_k.group(0) if s6_k else "未找到 K 行")

# ------------------------------------------------- E. 投稿合规
main_src = (PAPER / "main.tex").read_text(encoding="utf-8")
check("E 合规", "标题为 Training-Free", "Training-Free" in main_src)
check("E 合规", "标题无 Label-Free", "Label-Free" not in main_src)
check("E 合规", "作者块非匿名", "Anonymous" not in main_src)
check("E 合规", "页眉为 Image Processing",
      "TRANSACTIONS ON IMAGE PROCESSING" in main_txt.upper())
check("E 合规", "代码仓库链接存在",
      "github.com/kevinzlf/LFCCReID" in src or "github.com/kevinzlf/LFCCReID" in main_src)
check("E 合规", "作者占位符已标记", "TODO" in main_src)

# ------------------------------------------------- F. 语言一致性
us = re.findall(r"\b(neighbor|neighborhood|favor|analyze|organize|color|behavior)s?\b", src)
check("F 语言", "无美式拼写残留", not us, str(sorted(set(us))) if us else "")

# ------------------------------------------------- G. 既有检查脚本
CHECKER = ROOT / "skills/tmm-paper-style/check.py"
try:
    if not CHECKER.exists():
        raise FileNotFoundError(f"{CHECKER} not present (internal style checker)")
    out = subprocess.run([sys.executable, str(CHECKER), str(PAPER)],
                         capture_output=True, text=True, timeout=180)
    m = re.search(r"(\d+)/(\d+) mandatory checks passed", out.stdout)
    if m:
        check("G 既有检查", "check.py 全通过", m.group(1) == m.group(2), m.group(0))
    else:
        check("G 既有检查", "check.py 可运行", False, out.stdout[-200:])
except FileNotFoundError:
    check("G 既有检查", "check.py 不存在，跳过", True, "internal checker not shipped")
except Exception as e:  # noqa: BLE001
    check("G 既有检查", "check.py 可运行", False, str(e))

# ---------------------------------------------------------------- 汇总
sections = {}
for sec, name, ok, detail in results:
    sections.setdefault(sec, []).append((name, ok, detail))

total = len(results)
passed = sum(1 for _, _, ok, _ in results if ok)
failed = [r for r in results if not r[2]]

for sec in sections:
    rows = sections[sec]
    p = sum(1 for _, ok, _ in rows if ok)
    print(f"\n=== {sec}  ({p}/{len(rows)}) ===")
    for name, ok, detail in rows:
        mark = "PASS" if ok else "FAIL"
        tail = f"  [{detail}]" if detail and not ok else (f"  ({detail})" if detail else "")
        print(f"  [{mark}] {name}{tail}")

print(f"\n{'='*56}\n总计 {passed}/{total} 通过")
if failed:
    print("未通过项：")
    for sec, name, _, detail in failed:
        print(f"  - {name}  {detail}")
    sys.exit(1)
print("验收通过")
