"""Phase 6 文獻項目的測試報告資料（T502 起共用；T501 用 scripts/t501_report.py）。

  PYTHONPATH=. python3 scripts/lit_report.py T502 2026-12-18   # → docs/test-reports/data/2026-12-18_T502.json

先執行 scripts/lit_verify.py <Task>（連網查核）與 scripts/lit_write.py <Task>（產生 md/bib）。
內容：查核統計、文獻組成（類別、年份、主紀錄來源、內容依據種類、年份取自論文集名稱的筆數）、溯源檢查計數、
負對照（數據欄／貢獻句第一個數字 +1 必須被抓到）、第 4 節定位表（含子節）的判定分布
（判定關鍵詞可由候選清單 ``verdict_words`` 指定，預設 沿用／同類／延伸）、離線驗證錯誤。
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from sixaxis import literature as lit


def section(md: str, num: str) -> str:
    """第 num 節（`## 4.` 標題到下一個 `## ` 標題；含 `### 4.1` 等子節）。"""
    parts = re.split(r"(?m)^## ", md)
    return next(p for p in parts if p.startswith(num))


def report(task: str) -> dict:
    src, ver = lit.load_sources(task), lit.load_verify(task)
    V = {v["key"]: v for v in ver["results"]}
    passed = [c for c in src["candidates"] if V[c["key"]]["status"] == "pass"]
    md = lit.task_md(task).read_text(encoding="utf-8")
    bib = lit.parse_bib(lit.BIB.read_text(encoding="utf-8"))
    rel_nums = lambda c: lit.claim_numbers(re.sub(r"\{[A-Z]\d{3}[a-z]?\}", " ", c["relation"]))  # noqa: E731
    n_contrib = sum(len(lit.claim_numbers(c["contrib"])) for c in passed if V[c["key"]]["records"].get("arxiv"))
    n_rel = sum(len(rel_nums(c)) for c in passed)
    n_data = sum(len(lit.claim_numbers(e["data"])) for c in passed for e in c.get("evidence", []))
    links = Counter(t for c in passed for t in set(re.findall(r"\{([A-Z]\d{3}[a-z]?)\}", c["relation"])))
    pert = {"data": [0, 0], "contrib": [0, 0], "relation": [0, 0]}
    reports = lit.ROOT / "docs" / "test-reports"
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
        nums = rel_nums(c)
        if nums:  # 關係句：第一個數字 +1 後在所連報告中找不到（以小數位數相同的字串比對）
            tok = nums[0][0]
            dec = len(tok.split(".")[1]) if "." in tok else 0
            bumped = f"{nums[0][1] + 1:.{dec}f}"
            texts = [(reports / t).read_text(encoding="utf-8") for t in lit.link_targets(c["relation"], src["links"])]
            pert["relation"][0] += 1
            pert["relation"][1] += not any(lit.file_has_number(tx, bumped) for tx in texts)
    sec4 = section(md, "4.")
    rows = [r for r in sec4.splitlines() if re.match(r"\|\s*\d+\s*\|", r)]
    verdicts = Counter(re.split(r"(?<!\\)\|", r)[4].strip() for r in rows)  # 跳過儲存格內的跳脫 \|
    years = [V[c["key"]]["records"][V[c["key"]]["primary"]]["year"] for c in passed]
    basis = Counter(("OpenAlex" if "OpenAlex" in c["basis"] else "Semantic Scholar" if "Semantic Scholar" in c["basis"]
                     else "WebSearch" if "WebSearch" in c["basis"] else "其他")
                    for c in passed if c.get("basis") and not V[c["key"]]["records"].get("arxiv"))
    ysrc = Counter(V[c["key"]]["records"][V[c["key"]]["primary"]].get("year_source", "date") for c in passed)
    keys = {c["key"] for c in passed}
    return {
        "task": task,
        "verify_stats": ver["stats"],
        "passed": len(passed),
        "cited_in_md": len(set(lit.cited_keys(md)) & keys),
        "bib_entries_total": len(bib),
        "bib_entries_task": sum(e["key"] in keys for e in bib),
        "bib_types_task": dict(Counter(e["type"] for e in bib if e["key"] in keys)),
        "primary_source": dict(Counter(V[c["key"]]["primary"] for c in passed)),
        "year_source": dict(ysrc),
        "with_arxiv_abstract": sum(1 for c in passed if V[c["key"]]["records"].get("arxiv")),
        "basis_kinds": dict(basis),
        "year_range": [min(years), max(years)],
        "years_2015_2026": sum(2015 <= y <= 2026 for y in years),
        "years_2024_plus": sum(y >= 2024 for y in years),
        "by_category": dict(Counter(c["cat"] for c in passed)),
        "numbers_checked": {"contrib_vs_abstract": n_contrib, "relation_vs_reports": n_rel, "data_vs_quote": n_data},
        "relation_links": dict(sorted(links.items())),
        "perturbation": {k: {"n": a, "caught": b} for k, (a, b) in pert.items()},
        "positioning_rows": len(rows),
        "positioning_verdicts": dict(verdicts),
        "positioning_keywords": {w: sum(w in v for v in verdicts.elements())
                                 for w in src.get("verdict_words", ("沿用", "同類", "延伸"))},
        "positioning_citations": len({k for r in rows for k in lit.cited_keys(r)}),
        "validate_errors": lit.validate_task(task),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("date")
    a = ap.parse_args(argv)
    out = report(a.task)
    path = lit.ROOT / "docs" / "test-reports" / "data" / f"{a.date}_{a.task}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "verify_stats"}, ensure_ascii=False, indent=1))
    print("→", path.relative_to(lit.ROOT))


if __name__ == "__main__":
    main()
