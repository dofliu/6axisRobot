"""QA 抽查重現（2026-12-10）：F005 推移注入器靜態體間隙、F006 相機感知分層、F007 抓取死結升級。

與報告走同一程式路徑（`f006_report.cell_job`/`control_trial`、`f007_report.control_trial`/`bench_job`/`shift_job`），
只把各模組的快取目錄 `CACHE` 與彙總輸出 `OUT` 改到 QA 暫存目錄（不覆寫 data/ 的報告資料）：
* F007：相機 vs 真值幾何 486 組（全部）→ `f007_report.summarize` 的 control 區段與 data/2026-12-10_F007.json 比對；
  試驗台 A 開/關、C 開/關、D 開；班次 T305b λ_f = 20 seed 1（迴歸案例，F007 開）與報告逐欄比對。
* F006：受控試驗 1068 組（全部）→ control 區段比對；回合 T208d move 61/76/77/92、T304 P7 s61（F001–F006 開）與 F006 JSON 的
  rows 比對（結果、完工時間、正確物件數、預觸停止、警報/人員呼叫、拍照/合併/觸發張數）。T208d 61 同時是 F005 的示範回合。
* 新保留種子（報告未涵蓋）：
  - T208d 推移 seed 101–112 × F006 {開, 關}（目前預設＝F001–F006 開），含只讀相機普查；
  - T305b λ_f = 20 seed 6（F007 開/關配對）、seed 7（F007 開）：檢查升級是否皆為真死結、無死結班次開/關是否逐位元相同。

PYTHONPATH=.:scripts python3 scripts/qa_t8_repro.py [procs] [--summary]   # ≈ 55 分鐘（3 行程）；--summary 只由快取彙總
逐工作快取 $QA_CACHE（預設 <tmp>/qa_t8_cache），彙總寫 docs/qa/data/2026-12-10_T8_repro.json。
numpy：三份報告皆以 2.5.3 產生，重現請用同版本（CLAUDE.md）。
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
REF6 = ROOT / "data" / "2026-12-10_F006.json"
REF7 = ROOT / "data" / "2026-12-10_F007.json"
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-10_T8_repro.json"
TMP = Path(os.environ.get("QA_CACHE", Path(tempfile.gettempdir()) / "qa_t8_cache"))

HELD_T208D = list(range(101, 113))
CELLS6 = [("t208d", "move", s, None, True) for s in (61, 76, 77, 92)] + [("t304", "P7", 61, 1, True)]
SHIFTS7 = [("shift", 1, True), ("shift", 6, True), ("shift", 6, False), ("shift", 7, True)]
F7_T0 = 0.6  # 班次起點（模擬絕對時間）；dl_calls/operator_t 為班次時間，fin_times/alarms 為絕對時間
BENCH7 = [("bench", "A", True), ("bench", "A", False), ("bench", "C", True), ("bench", "C", False),
          ("bench", "D", True)]


def _mods():
    import f006_report as F6
    import f007_report as F7

    F6.CACHE = TMP / "f006"
    F6.OUT = TMP / "f006_summary.json"
    F7.CACHE = TMP / "f007"
    F7.OUT = TMP / "f007_summary.json"
    return F6, F7


def jobs() -> list:
    js = [("f7shift",) + j for j in SHIFTS7]
    js += [("f7bench",) + j for j in BENCH7]
    js += [("f6cell",) + j for j in CELLS6]
    js += [("f6cell", "t208d", "move", s, None, f6) for s in HELD_T208D for f6 in (True, False)]
    js += [("f7control",), ("f6control",)]
    return js


def run_job(j):
    F6, F7 = _mods()
    w = time.time()
    kind = j[0]
    if kind == "f7shift":
        r = F7.shift_job(j[1:])
    elif kind == "f7bench":
        r = F7.bench_job(j[1:])
    elif kind == "f6cell":
        r = F6.cell_job(j[1:])
    elif kind == "f7control":
        out = F7.CACHE / "control.json"
        if not out.exists():
            specs = F7.control_specs()
            t0 = time.time()
            rows = [F7.control_trial(s) for s in specs]
            F7.CACHE.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"rows": rows, "wall": time.time() - t0}, default=float))
        r = {"n": len(json.loads(out.read_text())["rows"])}
    elif kind == "f6control":
        out = F6.CACHE / "control.json"
        if not out.exists():
            specs = F6.control_specs()
            t0 = time.time()
            rows = [F6.control_trial(s) for s in specs]
            F6.CACHE.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"rows": rows, "wall": time.time() - t0}, ensure_ascii=False, default=float))
        r = {"n": len(json.loads(out.read_text())["rows"])}
    else:
        raise ValueError(j)
    return j, time.time() - w, {k: r.get(k) for k in ("outcome", "finished", "sorted", "operator", "n") if k in r}


def diff(a, b, path="", out=None, skip=("wall", "numpy")):
    """回傳 a、b 不同之處的路徑清單（浮點須完全相等）。"""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k in skip:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k} (missing {'a' if k not in a else 'b'})")
            else:
                diff(a[k], b[k], f"{path}/{k}", out, skip)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path} (len {len(a)} vs {len(b)})")
        else:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                diff(x, y, f"{path}[{i}]", out, skip)
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


def _j(x):
    return json.loads(json.dumps(x, ensure_ascii=False, default=float))


def summarize() -> dict:
    F6, F7 = _mods()
    ref6 = json.loads(REF6.read_text())
    ref7 = json.loads(REF7.read_text())
    res: dict = {"numpy": np.__version__}

    # ---- F007 control / bench / shift seed 1
    s7 = _j(F7.summarize())
    res["f007_control"] = {"diff": diff(s7.get("control", {}), ref7["control"]),
                           "side": {k: s7["control"]["side"][k] for k in ("status_agree", "decision_agree", "R_truth",
                                                                          "R_cam", "suggest_same", "err_mm_max")},
                           "corner": {k: s7["control"]["corner"][k] for k in ("status_agree", "decision_agree")},
                           "queue": {k: s7["control"]["queue"][k] for k in ("status_agree", "decision_agree",
                                                                            "R_truth", "R_cam")},
                           "wall": s7["control"]["wall"]}
    res["f007_bench"] = {k: {"diff": diff(v, ref7["bench"][k]),
                             "operator": [(o["why"], round(o["t"], 3)) for o in v["operator"]],
                             "skills": len(v["skills"]), "wall": v["wall"]}
                         for k, v in s7["bench"].items()}
    ref_sh = {(r["seed"], r["fix"]): r for r in ref7["shifts"]}
    res["f007_shifts"] = []
    for r in s7["shifts"]:
        row = {k: r[k] for k in ("seed", "fix", "finished", "sorted", "operator", "operator_t", "downtime",
                                 "availability", "scrapped", "pretouch_stops", "pick_fail", "load_skips", "wall")}
        row["dl_events"] = [(e["ev"], e.get("cls"), e.get("kind"), round(e["t"], 3), e.get("dur"))
                            for e in r["deadlocks"]]
        row["dl_calls"] = r["dl_calls"]
        row["final_audit"] = r["final_audit"]
        row["alarms_n"] = len(r["alarms"])
        o = ref_sh.get((r["seed"], r["fix"]))
        if o is not None:
            row["diff_vs_report"] = diff(r, o, skip=("wall", "numpy", "f006", "same_as_f006"))
        res["f007_shifts"].append(row)
    # 新種子 6/7（`f007_report.shift_jobs` 不含，直接讀快取）
    new = {}
    for _, seed, fix in SHIFTS7:
        p = F7.CACHE / f"{F7._key(('shift', seed, fix))}.json"
        if seed == 1 or not p.exists():
            continue
        r = json.loads(p.read_text())
        new[(seed, fix)] = r
        res.setdefault("f007_new_seeds", []).append({
            **{k: r[k] for k in ("seed", "fix", "finished", "sorted", "operator", "operator_t", "downtime",
                                 "availability", "scrapped", "pretouch_stops", "pick_fail", "load_skips", "wall")},
            "dl_events": [(e["ev"], e.get("cls"), e.get("body"), e.get("kind"), round(e["t"], 3),
                           [round(v, 4) for v in e["xy"]] if "xy" in e else None, e.get("dur"))
                          for e in r["deadlocks"]],
            "dl_calls": r["dl_calls"], "final_audit": r["final_audit"], "removed": r["removed"],
            "interventions": r["interventions"]})
    on6, off6 = new.get((6, True)), new.get((6, False))
    if on6 and off6:
        t_esc = min((c["t"] for c in on6["dl_calls"]), default=float("inf"))  # 班次時間
        pre = {"fin_times": [t for t in on6["fin_times"] if t - F7_T0 < t_esc],
               "alarms": [a for a in on6["alarms"] if a[1] - F7_T0 < t_esc]}
        pre_off = {"fin_times": [t for t in off6["fin_times"] if t - F7_T0 < t_esc],
                   "alarms": [a for a in off6["alarms"] if a[1] - F7_T0 < t_esc]}
        res["f007_pair6"] = {"t_first_escalation": t_esc, "identical_before": not diff(pre, pre_off),
                             "n_fin_before": len(pre["fin_times"]),
                             "on": {k: on6[k] for k in ("finished", "sorted", "downtime", "operator")},
                             "off": {k: off6[k] for k in ("finished", "sorted", "downtime", "operator")},
                             "alarms_identical": on6["alarms"] == off6["alarms"]}

    # ---- F006 control
    s6 = _j(F6.summarize())
    res["f006_control"] = {"diff": diff(s6.get("control", {}), ref6["control"]),
                           "pairs_total": {k: s6["control"]["pairs_total"][k]
                                           for k in ("trials", "merged", "parts", "old_found", "new_found",
                                                     "new_covered", "nonmerged", "nonmerged_identical", "max_err_mm")},
                           "reasons": s6["control"].get("reasons"), "wall": s6["control"]["wall"]}

    # ---- F006 回合（與 F006 JSON rows 比對）
    ref_rows = {(x["kind"], x["name"], x["seed"]): x for x in ref6["cells"]["rows"]}
    keys = ("outcome", "makespan", "n_correct", "stops", "operator", "alarms", "captures", "merged_captures",
            "flagged_captures", "changed_captures")
    cells = []
    for j in CELLS6:
        p = F6.CACHE / f"{F6._key(j)}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        st = [x for x in r.get("pretouch", []) if x.get("stopped")]
        cam = r["camera"]
        mine = {"outcome": r["outcome"], "makespan": r["makespan"], "n_correct": r.get("n_correct"),
                "stops": len(st), "operator": r["operator"], "alarms": r["alarms"], "captures": cam["captures"],
                "merged_captures": cam["merged_captures"], "flagged_captures": cam["flagged_captures"],
                "changed_captures": cam["changed_captures"]}
        o = ref_rows.get((j[0], j[1], j[2]), {})
        cells.append({"kind": j[0], "name": j[1], "seed": j[2], **mine,
                      "diff": diff(mine, {k: o.get(k) for k in keys}), "wall": r["wall"]})
    res["f006_cells"] = cells

    # ---- 新保留種子：T208d 101–112 × F006 開/關
    held = []
    for s in HELD_T208D:
        row = {"seed": s}
        for f6 in (True, False):
            p = F6.CACHE / f"{F6._key(('t208d', 'move', s, None, f6))}.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            cam = r["camera"]
            row["on" if f6 else "off"] = {
                "outcome": r["outcome"], "makespan": r["makespan"], "n_correct": r.get("n_correct"),
                "stops": sum(1 for x in r.get("pretouch", []) if x.get("stopped")), "operator": r["operator"],
                "alarms": r["alarms"], "captures": cam["captures"], "merged_captures": cam["merged_captures"],
                "flagged_captures": cam["flagged_captures"], "false_flags": len(cam["false_flags"]),
                "faults": [{k: f.get(k) for k in ("kind", "fired", "rule", "static_clear_mm", "items_clear_mm",
                                                  "legacy_clear_mm")} for f in r.get("faults", [])],
                "wall": r["wall"]}
        if "on" in row and "off" in row:
            a, b = row["on"], row["off"]
            row["identical"] = all(a[k] == b[k] for k in ("outcome", "makespan", "n_correct", "stops", "operator",
                                                          "alarms", "captures"))
        held.append(row)
    res["held_t208d"] = held
    on = [r["on"] for r in held if "on" in r]
    off = [r["off"] for r in held if "off" in r]
    from sixaxis.stats import wilson

    res["held_t208d_summary"] = {
        "n": len(on), "success_on": sum(r["outcome"] == "success" for r in on),
        "success_off": sum(r["outcome"] == "success" for r in off),
        "wilson_on": list(wilson(sum(r["outcome"] == "success" for r in on), len(on))) if on else None,
        "identical": sum(1 for r in held if r.get("identical")),
        "merged_eps_on": sum(1 for r in on if r["merged_captures"] > 0),
        "flagged_eps_on": sum(1 for r in on if r["flagged_captures"] > 0),
        "false_flags_on": sum(r["false_flags"] for r in on)}
    return res


def main():
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    procs = int(nums[0]) if nums else 3
    if "--summary" not in sys.argv:
        js = jobs()
        t0 = time.time()
        print(len(js), "jobs", flush=True)
        with Pool(procs) as p:
            for i, (j, w, r) in enumerate(p.imap_unordered(run_job, js, chunksize=1)):
                print(f"[{i + 1}/{len(js)} {time.time() - t0:.0f}s] {j} {w:.0f}s {r}", flush=True)
    res = summarize()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
