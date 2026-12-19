"""T504 研究定位與投稿規劃：報告資料 JSON（快照）→ PLAN.md 自動段落＋檢查。

  PYTHONPATH=. python3 scripts/t504_plan.py            # 重新計算快照（寫報告資料 JSON）並重寫 PLAN.md 的自動段落
  PYTHONPATH=. python3 scripts/t504_plan.py --check    # 只檢查：PLAN 自動段落與快照一致、查證紀錄與文件溯源 0 錯誤

快照內容：T501–T503 定位表 × 論文（inventory）、T602 預算估計（models/*_log.json 的最終模型）、
剩餘 ROADMAP 項目（2026-12-19 當時）的執行次數排程（目前順序 vs 建議順序）。PLAN 是有日期的計畫，
自動段落一律由快照產生（之後 ROADMAP 或 models/ 改變不會讓它過期）；venues 段落由 docs/papers/data/venues.json 產生。
排程起點＝本項之後的下一次開發執行日期（--start，預設 2026-12-20）；每日開發執行次數 papers.RUNS_PER_DAY。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

from sixaxis import cost
from sixaxis import papers as pp

DATE = "2026-12-19"
DATA = pp.ROOT / "docs" / "test-reports" / "data" / f"{DATE}_T504.json"
FIRST = ("T605", "T607", "T801")  # 建議提前（P1 需要的實驗＋P1 撰寫），其餘維持 ROADMAP 順序
FOCUS = ("T605", "T607", "T801", "T602", "T802", "T803")
DEADLINE_P1 = "2027-03-01"  # IROS 2027 截稿（venues.json：IEEE RAS 行事曆）


def compute(start: dt.date) -> dict:
    inv = pp.positioning_inventory()
    budget = pp.t602_budget(cost.training_ledger(cost.load_logs()))
    roadmap = (pp.DOCS / "ROADMAP.md").read_text(encoding="utf-8")
    cur = pp.remaining_leaves(roadmap, skip=("T504",))
    sug = pp.suggested_order(cur, FIRST)
    sc, ss = pp.schedule(cur, budget, start), pp.schedule(sug, budget, start)
    return {"task": "T504", "date": DATE,
            "inventory": {k: v for k, v in inv.items() if k != "detail"}, "inventory_rows": inv["detail"],
            "budget": budget, "run_assumptions": {k: list(v) for k, v in pp.RUN_ASSUMPTIONS.items()},
            "remaining": cur, "schedule_current": sc, "schedule_suggested": ss,
            "slack_days_p1": slack(sc, ss), "start": start.isoformat(), "deadline_p1": DEADLINE_P1,
            "suggested_first": list(FIRST), "runs_per_day": pp.RUNS_PER_DAY}


def slack(sc: list[dict], ss: list[dict]) -> dict:
    dl = dt.date.fromisoformat(DEADLINE_P1)
    return {name: (dl - dt.date.fromisoformat(next(r for r in s if r["id"] == "T801")["end"])).days
            for name, s in (("current", sc), ("suggested", ss))}


def sections(d: dict, venues: dict) -> dict[str, str]:
    """全部由快照 d 與查證紀錄 venues 產生。"""
    s = d["slack_days_p1"]
    sched = pp.schedule_table(d["schedule_current"], d["schedule_suggested"], FOCUS) + (
        f"\n\n起點 {d['start']}（下一次開發執行）、每日 {d['runs_per_day']} 次開發執行；P1 初稿（T801）完成到 "
        f"{d['deadline_p1']} 截稿的餘裕：目前順序 {s['current']} 天、建議順序 {s['suggested']} 天。")
    b = d["budget"]
    t602 = next(r["runs"] for r in d["schedule_current"] if r["id"] == "T602")
    assum = ["| 項目 | 估計執行次數 | 依據 |", "|---|---:|---|",
             f"| T602 | {t602} | 一路訓練到 8×＋checkpoint 的核·時 ÷ 每次 {b['core_h_per_run']} 核·時，另加評估 1 次 |"]
    assum += [f"| {k} | {n} | {why} |" for k, (n, why) in d["run_assumptions"].items()]
    assum.append("| 其餘 | 1 | 第一期與 T501–T503 每項 1 次開發執行完成 |")
    return {"inventory": pp.inventory_table({"per_paper": d["inventory"]["per_paper"]}),
            "venues": pp.venue_table(venues),
            "budget": pp.budget_table(b),
            "schedule": sched,
            "assumptions": "\n".join(assum)}


def check_docs() -> tuple[list[str], dict]:
    errs, docs = [], {}
    for name, path in [("PLAN", pp.PLAN), *pp.OUTLINES.items()]:
        r = pp.check_doc(path)
        docs[name] = r
        errs += [f"{name}: {e}" for e in r["trace_errors"] + r["link_errors"]]
        errs += [f"{name}: 文獻鍵不在 refs.bib：{k}" for k in r["missing_keys"]]
    return errs, docs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--start", default="2026-12-20")
    a = ap.parse_args(argv)
    venues = pp.load_venues()
    if a.check:
        d = json.loads(DATA.read_text(encoding="utf-8"))
    else:
        d = compute(dt.date.fromisoformat(a.start))
        d["venue_stats"] = pp.venue_stats(venues)
        DATA.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    text = pp.PLAN.read_text(encoding="utf-8")
    new = pp.render(text, sections(d, venues))
    if not a.check:
        pp.PLAN.write_text(new, encoding="utf-8")
    errs = [f"venues: {e}" for e in pp.check_venues(venues)]
    derr, docs = check_docs()
    errs += derr
    for e in errs:
        print("ERROR", e)
    if a.check:
        stale = new != text or d.get("venue_stats") != pp.venue_stats(venues)
        if stale:
            print("STALE docs/papers/PLAN.md 或報告資料的 venue_stats")
        return 1 if (errs or stale) else 0
    d["docs"] = {k: {"claims": v["claims"], "trace_errors": len(v["trace_errors"]),
                     "link_errors": len(v["link_errors"]), "links": v["links"],
                     "cited_keys": len(v["cited_keys"]), "missing_keys": v["missing_keys"],
                     "perturbation": {kk: vv for kk, vv in v["perturbation"].items() if kk != "missed_significant"}}
                 for k, v in docs.items()}
    d["errors"] = errs
    DATA.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"寫入 {pp.PLAN.relative_to(pp.ROOT)}、{DATA.relative_to(pp.ROOT)}；錯誤 {len(errs)}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
