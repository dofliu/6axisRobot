"""Phase 6 文獻：查核紀錄 → refs.bib＋文獻回顧 md 的自動段落（T501–T503 共用）。

  PYTHONPATH=. python3 scripts/lit_write.py T501          # 重寫 refs.bib 與 docs/literature/T501_*.md 的自動段落
  PYTHONPATH=. python3 scripts/lit_write.py T501 --check  # 只檢查（過期或驗證錯誤 → 結束碼 1）

refs.bib 由所有 docs/literature/data/*_verify.json 的通過條目產生（只用權威紀錄）；md 中
``<!-- auto:NAME -->`` … ``<!-- /auto:NAME -->`` 之間的內容由本腳本產生，其餘為人工撰寫。
"""

from __future__ import annotations

import argparse
import sys

from sixaxis import literature as lit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    md_path = lit.task_md(a.task)
    md = md_path.read_text(encoding="utf-8")
    new_md = lit.render_task_md(a.task, md)
    bib = lit.render_bib()
    errs = lit.validate_task(a.task)
    stale = []
    if new_md != md:
        stale.append(str(md_path.relative_to(lit.ROOT)))
    if not lit.BIB.exists() or lit.BIB.read_text(encoding="utf-8") != bib:
        stale.append(str(lit.BIB.relative_to(lit.ROOT)))
    for e in errs:
        print("ERROR", e)
    if a.check:
        for s in stale:
            print("STALE", s)
        return 1 if (errs or stale) else 0
    md_path.write_text(new_md, encoding="utf-8")
    lit.BIB.write_text(bib, encoding="utf-8")
    n = len(lit.parse_bib(bib))
    print(f"寫入 {md_path.relative_to(lit.ROOT)}、{lit.BIB.relative_to(lit.ROOT)}（{n} 筆）；驗證錯誤 {len(errs)}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
