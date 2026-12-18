"""Phase 6 文獻查核：候選清單 → 權威紀錄比對 → 查核紀錄 JSON（T501–T503 共用）。

  PYTHONPATH=. python3 scripts/lit_verify.py T501            # 查核（回應快取在 data/lit_cache/，不入庫）
  PYTHONPATH=. python3 scripts/lit_verify.py T501 --offline  # 只用快取（不連網；快取缺漏即視為查無）

輸入 docs/literature/data/<Task>_sources.json（識別碼＋預期標題/第一作者/年份，人工撰寫），
輸出 docs/literature/data/<Task>_verify.json（每個識別碼的查詢 URL、HTTP 狀態、比對結果；通過者的權威紀錄；
證據原句是否逐字出現在 arXiv 摘要）。規則見 sixaxis/literature.py。
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from sixaxis import literature as lit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--offline", action="store_true", help="只用快取")
    a = ap.parse_args(argv)
    src = lit.load_sources(a.task)
    t0 = time.time()
    results = []
    for i, c in enumerate(src["candidates"]):
        if a.offline:
            v = verify_offline(c)
        else:
            v = lit.verify_candidate(c)
        v["cat"] = c["cat"]
        v["src_hash"] = lit.cand_hash(c)
        v["evidence"] = lit.check_evidence(c, v)
        results.append(v)
        flag = "OK " if v["status"] == "pass" else "REJ"
        print(f"[{i + 1:2d}/{len(src['candidates'])}] {flag} {c['key']:28s} "
              + "; ".join(f"{q['kind']}={q['result']}" for q in v["queries"])
              + ("" if v["status"] == "pass" else "  ← " + " / ".join(v["reasons"])), flush=True)
    nq = sum(len(v["queries"]) for v in results)
    out = {
        "task": a.task,
        "date": src["date"],
        "rules": {"title_min": lit.TITLE_MIN, "author": "第一作者姓氏（去重音、小寫）相同",
                  "year": "預期年份 ∈ 紀錄的 published-print/issued/published-online 年份；arXiv 用首版年份",
                  "pass": "至少一個權威紀錄三項皆符合", "bib": "只由權威紀錄產生"},
        "stats": {
            "candidates": len(results),
            "pass": sum(v["status"] == "pass" for v in results),
            "reject": sum(v["status"] == "reject" for v in results),
            "queries": nq,
            "queries_by_kind": {k: sum(q["kind"] == k for v in results for q in v["queries"])
                                for k in ("doi", "arxiv", "url")},
            "query_results": {r: sum(q["result"] == r for v in results for q in v["queries"])
                              for r in ("match", "mismatch", "not_found")},
            "rejected_ids": sum(len(v["rejected_ids"]) for v in results if v["status"] == "pass"),
            "evidence": sum(len(v["evidence"]) for v in results),
            "evidence_found": sum(e["found"] for v in results for e in v["evidence"]),
            "http_live": lit.NET["live"],
            "http_cached": lit.NET["cache"],
            "seconds": round(time.time() - t0, 1),
        },
        "results": results,
    }
    path = lit.LIT / "data" / f"{a.task}_verify.json"
    if lit.NET["live"] == 0 and path.exists():  # 全部取自快取：保留上次連網查核的時間與請求數
        prev = json.loads(path.read_text(encoding="utf-8"))["stats"]
        out["stats"]["live_run"] = prev.get("live_run") or {k: prev[k] for k in ("seconds", "http_live")
                                                           if k in prev}
    else:
        out["stats"]["live_run"] = {"seconds": out["stats"]["seconds"], "http_live": lit.NET["live"]}
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["stats"], ensure_ascii=False))
    print("→", path.relative_to(lit.ROOT))
    return 0


def verify_offline(c):
    """只讀快取：把 _get 換成快取查詢（缺漏 → 404）。"""
    orig = lit._get

    def cached(url, accept="application/json", cache=lit.CACHE, sleep=0.0, retries=3):
        import hashlib
        f = lit.CACHE / f"{hashlib.sha256(url.encode()).hexdigest()[:24]}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            return d["status"], d["body"]
        return 404, ""

    lit._get = cached
    try:
        return lit.verify_candidate(c)
    finally:
        lit._get = orig


if __name__ == "__main__":
    sys.exit(main())
