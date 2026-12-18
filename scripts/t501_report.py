"""T501 測試報告資料：查核統計＋溯源檢查計數＋負對照 → docs/test-reports/data/2026-12-18_T501.json。

  PYTHONPATH=. python3 scripts/t501_report.py

先執行 scripts/lit_verify.py T501（連網查核）與 scripts/lit_write.py T501（產生 md/bib）。
"""

from __future__ import annotations

import json
import re
from collections import Counter

from sixaxis import literature as lit

OUT = lit.ROOT / "docs" / "test-reports" / "data" / "2026-12-18_T501.json"


def main():
    src, ver = lit.load_sources("T501"), lit.load_verify("T501")
    V = {v["key"]: v for v in ver["results"]}
    passed = [c for c in src["candidates"] if V[c["key"]]["status"] == "pass"]
    md = lit.task_md("T501").read_text(encoding="utf-8")
    bib = lit.parse_bib(lit.BIB.read_text(encoding="utf-8"))
    # 溯源檢查計數
    n_contrib = sum(len(lit.claim_numbers(c["contrib"])) for c in passed if V[c["key"]]["records"].get("arxiv"))
    n_rel = sum(len(lit.claim_numbers(re.sub(r"\{[A-Z]\d{3}[a-z]?\}", " ", c["relation"]))) for c in passed)
    n_data = sum(len(lit.claim_numbers(e["data"])) for c in passed for e in c.get("evidence", []))
    links = Counter(t for c in passed for t in set(re.findall(r"\{([A-Z]\d{3}[a-z]?)\}", c["relation"])))
    # 負對照：數據欄第一個數字 +1、貢獻句第一個數字 +1
    pert = {"data": [0, 0], "contrib": [0, 0]}
    for c in passed:
        for e in c.get("evidence", []):
            nums = lit.claim_numbers(e["data"])
            if nums:
                pert["data"][0] += 1
                pert["data"][1] += not lit._has(lit.ref_numbers(e["quote"]), nums[0][1] + 1)
        ax = (V[c["key"]]["records"].get("arxiv") or {}).get("abstract", "")
        nums = lit.claim_numbers(c["contrib"])
        if ax and nums:
            pert["contrib"][0] += 1
            pert["contrib"][1] += not lit._has(lit.ref_numbers(ax), nums[0][1] + 1)
    sec4 = md.split("## 4.")[1].split("## 5.")[0]
    verdicts = Counter(r.split("|")[4].strip() for r in sec4.splitlines() if re.match(r"\|\s*\d+\s*\|", r))
    sources = Counter(V[c["key"]]["primary"] for c in passed)
    years = [V[c["key"]]["records"][V[c["key"]]["primary"]]["year"] for c in passed]
    out = {
        "task": "T501",
        "verify_stats": ver["stats"],
        "passed": len(passed),
        "cited_in_md": len(set(lit.cited_keys(md))),
        "bib_entries": len(bib),
        "bib_types": dict(Counter(e["type"] for e in bib)),
        "primary_source": dict(sources),
        "with_arxiv_abstract": sum(1 for c in passed if V[c["key"]]["records"].get("arxiv")),
        "year_range": [min(years), max(years)],
        "years_2015_2026": sum(2015 <= y <= 2026 for y in years),
        "by_category": dict(Counter(c["cat"] for c in passed)),
        "numbers_checked": {"contrib_vs_abstract": n_contrib, "relation_vs_reports": n_rel, "data_vs_quote": n_data},
        "relation_links": dict(sorted(links.items())),
        "perturbation": {k: {"n": a, "caught": b} for k, (a, b) in pert.items()},
        "consistency_rows": sum(verdicts.values()),
        "consistency_verdicts": dict(verdicts),
        "validate_errors": lit.validate_task("T501"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "verify_stats"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
