"""QA 抽查重現（2026-12-09）：T305b 隨機故障班次、F004 預觸排除、F003 鬆爪接觸修正。

T305b（`scripts/t305b_report.job`，同一程式路徑，F004 關）：
* 逐班重現：λ_f = 20 seed 3（12 個故障、全部自動恢復），與 data/2026-12-09_T305b.json 比對整份逐班紀錄（wall 除外）。
F004（`scripts/f004_report.job`，同一程式路徑）：
* 迴歸案例班次 λ_f = 20 seed 1、F004 開：與 data/2026-12-09_F004.json 的 shift.rows 比對（成品/分類/人員呼叫/停機/排除事件時刻）；
  另跑 λ_f = 20 seed 2、λ_f = 10 seed 2（F004 開；QA 發現停機時窗截斷不一致，取得跨班末介入的實際起訖）。
* 新保留種子（報告未涵蓋）：
  - T208d 推移 seed 45–66、F003 開＋F004 開，與 F003 報告同種子（data/f003_runs/cell.jsonl，F004 前）配對；
  - T304 推移（P1 nth 1、P7 nth 1–5，seed = nth + 36／nth + 48；報告用 nth、+12、+24）× F004 {關, 開}（F003 關，同報告配對）。
F003（`contactfix.release_trial`）：受控試驗子集 32 次（4 物件 × Δψ {95, 135, 180, −135} × 偏角 0.8° × 放到底 × 修正開/關），
與 data/f003_runs/bench.json 逐筆比對。

PYTHONPATH=.:scripts python3 scripts/qa_t7_repro.py [procs]
逐筆快取 $QA_RAW（預設 /tmp/qa_t7_raw.jsonl），彙總寫 docs/qa/data/2026-12-09_T7_repro.json。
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
REF_T305B = ROOT / "data" / "2026-12-09_T305b.json"
REF_F004 = ROOT / "data" / "2026-12-09_F004.json"
REF_F003_CELL = ROOT / "data" / "f003_runs" / "cell.jsonl"
REF_F003_BENCH = ROOT / "data" / "f003_runs" / "bench.json"
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-09_T7_repro.json"
RAW = Path(os.environ.get("QA_RAW", "/tmp/qa_t7_raw.jsonl"))
TMP = Path(tempfile.gettempdir()) / "qa_t7_cache"

HELD = list(range(45, 67))
T304_NEW = [("P1", 1, 37), ("P1", 1, 49)] + [("P7", n, n + o) for n in range(1, 6) for o in (36, 48)]
BENCH = [(k, d, 0.8, 0.0, fx) for k in ("block60", "cube", "block40", "cyl") for d in (95, 135, 180, -135)
         for fx in (False, True)]
CELL_KEYS = ("outcome", "success", "n_correct", "n_items", "makespan", "tree_status", "final", "alarms", "operator",
             "recoveries", "skills")


def _key(j) -> str:
    return json.dumps(j)


def _slim(m: dict) -> dict:
    import f002_report as F

    s = F._slim(m)
    s["bans"] = [{k: v for k, v in b.items() if k != "pts"} for b in m.get("bans", [])]
    s["release_purges"] = m.get("release_purges", [])
    return s


def job(j):
    kind = j[0]
    w = time.time()
    TMP.mkdir(parents=True, exist_ok=True)
    if kind == "t305b":
        import t305b_report as T

        T.CACHE = TMP
        _, cond, seed = j
        res = T.job((cond, seed))
    elif kind in ("f004shift", "t304"):
        import f004_report as F4

        F4.CACHE = TMP
        if kind == "f004shift":
            _, cond, seed = j
            r = F4.job(("shift", cond, seed, None, True))
            res = {k: r[k] for k in ("finished", "sorted", "pretouch_stops", "downtime", "availability", "scrapped",
                                     "operator", "removed", "audit_bad", "final_audit", "bans", "alarms",
                                     "interventions")}
        else:
            _, name, nth, seed, f4 = j
            res = F4.job(("t304", name, seed, nth, f4))
    elif kind == "held":
        import f002_report as F

        from sixaxis.guard import run_guard_cell

        F._instrument()
        _, seed, f4 = j
        res = _slim(run_guard_cell(seed, "move", guard=True, f003=True, f004=f4, f005=False, f006=False, f013=False))
    else:  # bench
        from sixaxis.contactfix import release_trial

        _, k, d, yo, zr, fx = j
        res = release_trial(k, d, yaw_off_deg=yo, z_rel=zr, fix=fx)
    return {"job": list(j), "res": res, "wall": time.time() - w, "numpy": np.__version__}


def jobs() -> list:
    js = [("f004shift", "r20", 1), ("t305b", "r20", 3), ("f004shift", "r20", 2),
          ("f004shift", "r10", 2)]
    js += [("held", s, True) for s in HELD]
    js += [("t304", nm, n, s, f4) for nm, n, s in T304_NEW for f4 in (False, True)]
    js += [("bench",) + b for b in BENCH]
    return [list(j) for j in js]


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=float) == json.dumps(b, sort_keys=True, default=float)


def _norm(x):
    return json.loads(json.dumps(x, default=float))


def summarize(done: dict) -> dict:
    from scipy.stats import binomtest

    from sixaxis.stats import wilson

    out: dict = {"numpy": np.__version__}
    # ---- T305b 逐班
    T = json.loads(REF_T305B.read_text())
    ref = {(r["cond"], r["seed"]): r for r in T["runs"]}
    d = done.get(_key(["t305b", "r20", 3]))
    if d:
        a, b = _norm(d["res"]), ref[("r20", 3)]
        keys = sorted(set(a) | set(b) - {"wall"})
        diff = [k for k in keys if k != "wall" and not _same(a.get(k), b.get(k))]
        out["t305b_r20_s3"] = {"n_keys": len(keys), "diff_keys": diff, "identical": not diff,
                               "finished": a["finished"], "sorted": a["sorted"], "n_faults": len(a["faults"]),
                               "availability": a["availability"], "wall_s": d["wall"], "report_wall_s": b.get("wall")}
    # ---- F004 班次（迴歸案例 seed 1＋seed 2）
    F4 = json.loads(REF_F004.read_text())
    for cd, sd in (("r20", 1), ("r20", 2), ("r10", 2)):
        row = next(r for r in F4["shift"]["rows"] if r["cond"] == cd and r["seed"] == sd)
        d = done.get(_key(["f004shift", cd, sd]))
        if not d:
            continue
        g = _norm(d["res"])
        mine = {"finished": g["finished"], "sorted": g["sorted"], "pretouch_stops": g["pretouch_stops"],
                "pick_fail": sum(1 for x in g["alarms"] if x["kind"] == "pick_fail"),
                "operator": [o["why"] for o in g["operator"]], "downtime": g["downtime"],
                "availability": g["availability"], "scrapped": g["scrapped"],
                "removed": [[x["cls"], x["why"]] for x in g["removed"]], "audit_bad": len(g["audit_bad"]),
                "abnormal_end": len(g["final_audit"]["abnormal"]),
                "bans": [{k2: v for k2, v in x.items() if k2 != "pts"} for x in g.get("bans", [])]}
        cmp = {k: {"repro": mine[k], "report": row["new"][k], "same": _same(mine[k], row["new"][k])} for k in mine}
        out[f"f004_{cd}_s{sd}"] = {"identical": all(v["same"] for v in cmp.values()), "cmp": cmp, "wall_s": d["wall"],
                                  "interventions": [{k: iv.get(k) for k in ("t0", "t1", "D", "causes", "removed")}
                                                    for iv in g["interventions"]]}
    # ---- F004 新保留種子：T208d 45–66（F003 開）vs F003 報告
    f3 = {}
    for ln in REF_F003_CELL.read_text().splitlines():
        r = json.loads(ln)
        jj = json.loads(r["job"])
        if jj[0] == "held" and jj[4] and jj[5] and jj[6] is None:
            f3[jj[2]] = r["res"]
    pairs = []
    for s in HELD:
        d = done.get(_key(["held", s, True]))
        if not d:
            continue
        n, o = _norm(d["res"]), f3[s]
        st = lambda r: sum(1 for p in r.get("pretouch", []) if p.get("stopped"))  # noqa: E731
        pairs.append({"seed": s, "old": {"outcome": o["outcome"], "n_correct": o["n_correct"], "stops": st(o),
                                         "operator": o["operator"], "makespan": o["makespan"],
                                         "pick_fail": o["alarms"].count("pick_fail")},
                      "new": {"outcome": n["outcome"], "n_correct": n["n_correct"], "stops": st(n),
                              "operator": n["operator"], "makespan": n["makespan"],
                              "pick_fail": n["alarms"].count("pick_fail"), "bans": n["bans"]},
                      "identical": all(_same(n.get(k), o.get(k)) for k in CELL_KEYS)})
    if pairs:
        so = sum(p["old"]["outcome"] == "success" for p in pairs)
        sn = sum(p["new"]["outcome"] == "success" for p in pairs)
        b = sum(1 for p in pairs if p["old"]["outcome"] == "success" and p["new"]["outcome"] != "success")
        c = sum(1 for p in pairs if p["old"]["outcome"] != "success" and p["new"]["outcome"] == "success")
        out["held_t208d"] = {
            "n": len(pairs), "success_f003": so, "success_f004": sn, "b_c": [b, c],
            "p": float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0,
            "wilson_f004": wilson(sn, len(pairs)), "silent_f004": sum(p["new"]["outcome"] == "silent" for p in pairs),
            "identical": sum(p["identical"] for p in pairs),
            "ban_events": {ev: sum(1 for p in pairs for x in p["new"]["bans"] if x["ev"] == ev)
                           for ev in ("add", "expire", "skip", "escalate")},
            "dmakespan": [round(p["new"]["makespan"] - p["old"]["makespan"], 3) for p in pairs],
            "pairs": pairs}
    # ---- F004 新種子：T304 推移
    tp = []
    for nm, n, s in T304_NEW:
        a, b2 = done.get(_key(["t304", nm, n, s, False])), done.get(_key(["t304", nm, n, s, True]))
        if not (a and b2):
            continue
        o, nn = _norm(a["res"]), _norm(b2["res"])
        tp.append({"name": nm, "nth": n, "seed": s,
                   "old": {"outcome": o["outcome"], "makespan": o["makespan"], "operator": o["operator"],
                           "pick_fail": o["alarms"].count("pick_fail"),
                           "stops": sum(1 for p in o.get("pretouch", []) if p.get("stopped"))},
                   "new": {"outcome": nn["outcome"], "makespan": nn["makespan"], "operator": nn["operator"],
                           "pick_fail": nn["alarms"].count("pick_fail"),
                           "stops": sum(1 for p in nn.get("pretouch", []) if p.get("stopped")),
                           "bans": nn.get("bans", [])},
                   "overlap_mm": [f.get("overlap_mm") for f in nn.get("faults", []) if isinstance(f, dict)],
                   "identical": o["skills"] == nn["skills"] and o["makespan"] == nn["makespan"]})
    if tp:
        so = sum(p["old"]["outcome"] == "success" for p in tp)
        sn = sum(p["new"]["outcome"] == "success" for p in tp)
        b = sum(1 for p in tp if p["old"]["outcome"] == "success" and p["new"]["outcome"] != "success")
        c = sum(1 for p in tp if p["old"]["outcome"] != "success" and p["new"]["outcome"] == "success")
        out["t304_new"] = {"n": len(tp), "success_f004_off": so, "success_f004_on": sn, "b_c": [b, c],
                           "p": float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0,
                           "pick_fail_off": sum(p["old"]["pick_fail"] for p in tp),
                           "pick_fail_on": sum(p["new"]["pick_fail"] for p in tp),
                           "identical": sum(p["identical"] for p in tp), "pairs": tp}
    # ---- F003 受控試驗子集
    B = json.loads(REF_F003_BENCH.read_text())["rows"]
    bref = {(r["kind"], round(r["dpsi_deg"]), r["yaw_off_deg"], round(r["z_rel_mm"], 3), r["fix"]): r for r in B}
    br = []
    for jb in BENCH:
        d = done.get(_key(["bench", *jb]))
        if not d:
            continue
        g = _norm(d["res"])
        k = (jb[0], jb[1], jb[2], round(jb[3] * 1e3, 3), jb[4])
        r = bref[k]
        br.append({"case": list(jb), "identical": _same(g, r), "locked": g["locked"], "locked_ref": r["locked"],
                   "n_stale": g["n_stale"], "both_pads": g["both_pads"], "purges": g["purges"],
                   "obj_dxy_mm": g["obj_dxy_mm"], "max_angle_deg": g["max_angle_deg"]})
    if br:
        out["f003_bench"] = {"n": len(br), "identical": sum(x["identical"] for x in br),
                             "locked_old": sum(x["locked"] for x in br if not x["case"][4]),
                             "locked_new": sum(x["locked"] for x in br if x["case"][4]), "rows": br}
    return out


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    done = {}
    if RAW.exists():
        for ln in RAW.read_text().splitlines():
            if ln.strip():
                d = json.loads(ln)
                done[_key(d["job"])] = d
    todo = [j for j in jobs() if _key(j) not in done]
    print(f"{len(done)} cached, {len(todo)} to run", flush=True)
    w = time.time()
    if todo:
        with Pool(procs) as pool, RAW.open("a") as fh:
            for d in pool.imap_unordered(job, todo):
                done[_key(d["job"])] = d
                fh.write(json.dumps(d, default=float) + "\n")
                fh.flush()
                r = d["res"]
                tag = (f"fin {r.get('finished')} sorted {r.get('sorted')}" if d["job"][0] in ("t305b", "f004shift")
                       else (f"locked {r.get('locked')}" if d["job"][0] == "bench"
                             else f"{r.get('outcome')} {r.get('n_correct')}/{r.get('n_items')}"))
                print(f"[{time.time() - w:7.1f}s] {d['job']} {tag} wall {d['wall']:.0f}s", flush=True)
    res = summarize(done)
    res["wall_total_s"] = time.time() - w
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    brief = {k: ({kk: vv for kk, vv in v.items() if kk not in ("pairs", "rows", "cmp")} if isinstance(v, dict) else v)
             for k, v in res.items()}
    print(json.dumps(brief, indent=1, default=float, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
