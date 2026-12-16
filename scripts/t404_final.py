"""T404 技術總報告：重新產生 docs/FINAL_REPORT.md 的自動段落並執行全部檢查。

    PYTHONPATH=. python3 scripts/t404_final.py            # 寫回自動段落、檢查、寫 JSON
    PYTHONPATH=. python3 scripts/t404_final.py --check    # 只檢查（不寫檔）；有錯誤或自動段落過期 → 結束碼 1

檢查內容見 sixaxis/finalreport.py：數值溯源（含負對照與同行共現統計）、連結與錨點、任務涵蓋、圖表編號、參考文獻。
JSON 寫到 docs/test-reports/data/<date>_T404.json（T404 測試報告的數字來源）。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from sixaxis import finalreport as fr

ERR_KEYS = ("trace_errors", "link_errors", "coverage_errors", "caption_errors", "reference_errors")


def section_stats(text: str) -> list[dict]:
    """每個二級章節的數值記號數與出處報告數（T404 報告的分佈表）。"""
    cs, _ = fr.claims(text)
    heads = [(i + 1, line[3:].strip()) for i, line in enumerate(text.splitlines()) if line.startswith("## ")]
    out = []
    for k, (ln, name) in enumerate(heads):
        end = heads[k + 1][0] if k + 1 < len(heads) else 10 ** 9
        sel = [c for c in cs if ln <= c.line < end]
        if not sel:
            continue
        out.append({"section": name, "claims": len(sel),
                    "significant": sum(fr.token_class(c.token) == "significant" for c in sel),
                    "sources": len({p for c in sel for p in c.sources})})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="只檢查，不寫檔")
    ap.add_argument("--date", default="2026-12-16", help="JSON 檔名日期")
    a = ap.parse_args()

    text = fr.REPORT.read_text(encoding="utf-8")
    new = fr.generate(text)
    if not a.check and new != text:
        fr.REPORT.write_text(new, encoding="utf-8")
        print(f"已更新自動段落：{fr.REPORT.relative_to(fr.ROOT)}")
        text = new
    res = fr.audit(text)
    errs = {k: res[k] for k in ERR_KEYS}
    n_err = sum(len(v) for v in errs.values()) + (0 if res["up_to_date"] else 1)
    pc = fr.perturbation_control(text)
    co = fr.cooccurrence(text)
    print(f"行數 {res['lines']}、字元 {res['chars']}；數值記號 {res['claims']}（significant "
          f"{res['claims_by_class']['significant']}、small {res['claims_by_class']['small']}），"
          f"含數字的句/列 {res['blocks_with_numbers']}，出處檔案 {res['sources']} {dict(res['sources_by_kind'])}")
    print(f"負對照：significant {pc['by_class']['significant']['caught']}/{pc['by_class']['significant']['total']}、"
          f"small {pc['by_class']['small']['caught']}/{pc['by_class']['small']['total']}；"
          f"同行共現 {co['cooccur']}/{co['significant']}（單獨 {co['alone']}），共現規則負對照 {co['caught']}/{co['perturbed']}")
    print(f"連結 {res['links']}；涵蓋 {res['coverage']}；圖 {res['figures']}、表 {res['tables']}；文獻 {res['refs']}；"
          f"自動段落最新 {res['up_to_date']}")
    for k, v in errs.items():
        for e in v:
            print(f"[{k}] {e}")
    if not res["up_to_date"]:
        print("[auto] 自動段落過期：執行 PYTHONPATH=. python3 scripts/t404_final.py")
    if not a.check:
        cs, _ = fr.claims(text)
        per_src = Counter(p.name for c in cs for p in c.sources[:1])
        out = {
            "audit": {k: v for k, v in res.items()},
            "perturbation": pc,
            "cooccurrence": co,
            "sections": section_stats(text),
            "top_sources": per_src.most_common(10),
            "errors": n_err,
        }
        path = fr.DOCS / "test-reports" / "data" / f"{a.date}_T404.json"
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"JSON：{path.relative_to(fr.ROOT)}")
    print("通過" if n_err == 0 else f"錯誤 {n_err} 項")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
