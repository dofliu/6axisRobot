"""T402 文件網站產生器（GitHub Pages：main 分支 /docs）。

用法（repo 根目錄）：
    PYTHONPATH=. python3 scripts/t402_site.py            # 產生缺少的縮圖、寫 docs/index.html 與 docs/.nojekyll
    PYTHONPATH=. python3 scripts/t402_site.py --check    # 只檢查：catalog 可溯源、index.html 為最新、連結皆存在
    PYTHONPATH=. python3 scripts/t402_site.py --force-thumbs   # 重新擷取全部縮圖
    PYTHONPATH=. python3 scripts/t402_site.py --stats out.json # 另存統計（報告用）

完成新任務後：在 docs/site/catalog.json 加條目（摘要＋2–4 個附原文 quote 的指標）→ 執行本腳本 → 提交
docs/index.html 與新縮圖。tests/test_docsite.py 會檢查這些條件。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sixaxis import docsite

ROOT = docsite.ROOT


def link_report(page: str, docs: Path) -> dict:
    local = docsite.local_links(page)
    blobs = docsite.blob_links(page)
    missing = sorted({u for u in local if not (docs / u).exists()}
                     | {u for u in blobs if not (ROOT / u).exists()})
    return {"local": len(local), "local_unique": len(set(local)), "blob": len(blobs),
            "blob_unique": len(set(blobs)), "missing": missing}


def _tasks_rows():
    _, tasks = docsite.parse_roadmap((ROOT / "docs" / "ROADMAP.md").read_text(encoding="utf-8"))
    rows = docsite.parse_index((ROOT / "docs" / "test-reports" / "INDEX.md").read_text(encoding="utf-8"))
    return tasks, rows


def stats(page: str, model: dict, docs: Path) -> dict:
    thumbs = sorted((docs / "site" / "thumbs").glob("*.jpg"))
    sizes = [p.stat().st_size for p in thumbs]
    cards = model["cards"]
    return {
        "stats": model["stats"],
        "cards": len(cards),
        "cards_with_video": sum(c.thumb is not None for c in cards),
        "cards_with_metrics": sum(bool(c.entry.get("metrics")) for c in cards),
        "html_bytes": len(page.encode("utf-8")),
        "thumbs": len(thumbs),
        "thumb_bytes_total": sum(sizes),
        "thumb_bytes_max": max(sizes) if sizes else 0,
        "links": link_report(page, docs),
        "perturbation": docsite.perturbation_control(*_tasks_rows(), docsite.load_catalog(),
                                                      docs / "test-reports"),
        "contrast": {name: {f"{fg}/{bg}": round(docsite.contrast(t[fg], t[bg]), 2) for fg, bg in docsite.TEXT_PAIRS}
                     for name, t in zip(("light", "dark"), docsite.theme_tokens())},
        "numpy": np.__version__,
        "per_phase": {str(n): {"cards": sum(c.task.phase == n for c in cards),
                               "done": sum(c.task.phase == n and c.task.status == "done" for c in cards)}
                      for n, _ in model["phases"]},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="只檢查，不寫檔")
    ap.add_argument("--force-thumbs", action="store_true")
    ap.add_argument("--stats", type=Path, help="統計 JSON 輸出路徑")
    ap.add_argument("--draft", action="store_true", help="catalog 檢查失敗也照樣產生（只列警告；不可提交）")
    a = ap.parse_args(argv)
    docs = ROOT / "docs"
    if a.check:
        page, model = docsite.build(ROOT, write=False)
        problems = []
        if not docsite.OUT.exists() or docsite.OUT.read_text(encoding="utf-8") != page:
            problems.append("docs/index.html 不是最新（請執行 PYTHONPATH=. python3 scripts/t402_site.py）")
        lr = link_report(page, docs)
        problems += [f"連結目標不存在：{u}" for u in lr["missing"]]
        for p in problems:
            print("✗", p)
        print("OK" if not problems else f"{len(problems)} 個問題")
        return 1 if problems else 0
    model = docsite.collect(ROOT, strict=not a.draft)
    made = docsite.make_thumbs(model, docs, force=a.force_thumbs)
    page, model = docsite.build(ROOT, strict=not a.draft)
    for e in model["errors"]:
        print("⚠ 草稿：", e)
    s = stats(page, model, docs)
    print(f"縮圖新增 {len(made)}；index.html {s['html_bytes'] / 1024:.1f} KB；卡片 {s['cards']}（有動畫 {s['cards_with_video']}）；"
          f"連結 {s['links']['local']}＋{s['links']['blob']}，缺 {len(s['links']['missing'])}")
    if a.stats:
        a.stats.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    return 1 if s["links"]["missing"] or model["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
