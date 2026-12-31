"""F001 修正驗證：抓取置中檢查失敗時「在搬運高度張爪」（舊）vs「下降到台面上方 3 mm 再張爪」（新，`low_release`）
＋取料失敗後重拍清點（`GuardConfig.recount`）。兩者以 `f001=True/False` 一起切換（結果欄位 `low_release` 即此旗標）。

配對比較（同一情境、同一故障亂數，只差旗標）：
  * T208d 取料前推移（move）情境 × 整合版（guard=True）× seed 1–22（1–11 為 T208d 報告種子、12–22 為 QA 保留種子）；
  * T304 move 故障：P1 nth 1 與 P7 nth 1–5（報告：seed = nth），另加保留種子 seed = nth + 12；
  * 標稱回合（T208d nominal seed 1–4）兩種旗標逐位元相同檢查（置中失敗分支不會被執行）。

用法：PYTHONPATH=. python3 scripts/f001_report.py [--procs 4]  → data/2026-12-08_F001.json
      PYTHONPATH=. python3 scripts/f001_report.py --summary   → 印出報告表格
      PYTHONPATH=<numpy 2.4.6>:. python3 scripts/f001_report.py --repro → data/2026-12-08_F001_repro.json
        （T208d 報告重現：推移 seed 1–11 舊行為、標稱 seed 1–11 新行為 vs data/2026-12-06_T208d.json）
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

OUT = Path("data/2026-12-08_F001.json")
T208D_SEEDS = list(range(1, 23))
T304_PROGS = {"P1": "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件", "P7": "Sort all objects while machining 4 parts"}
T304_CASES = [("P1", 1)] + [("P7", n) for n in range(1, 6)]
NOMINAL_SEEDS = [1, 2, 3, 4]


def _pose(cid, body):
    import pybullet as pb

    p, q = pb.getBasePositionAndOrientation(body, physicsClientId=cid)
    R = np.array(pb.getMatrixFromQuaternion(q)).reshape(3, 3)
    return p, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def _instrument():
    """在下一次相機拍照（重拍）當下補記被放回物件的狀態——這是行為樹看到的狀態（只讀，不改模擬）。"""
    from sixaxis.taskcell import TaskCell, where

    if getattr(TaskCell, "_f001_wrapped", False):
        return
    orig = TaskCell._camera

    def _camera(self):
        for r in self.pick_release:
            if "seen_t" not in r:
                p, tilt = _pose(self.s.cid, r["body"])
                r.update(seen_t=self.t, seen_tilt_deg=tilt, seen_where=where(p),
                         seen_from_grip_mm=float(np.hypot(p[0] - r["xy_grip"][0], p[1] - r["xy_grip"][1]) * 1e3))
        return orig(self)

    TaskCell._camera = _camera
    TaskCell._f001_wrapped = True


def _slim(m: dict) -> dict:
    keep = ("seed", "scenario", "outcome", "success", "n_correct", "n_items", "makespan", "tree_status", "disturbed",
            "goal_ok", "pick_release", "final", "faults")
    s = {k: m[k] for k in keep if k in m}
    s["alarms"] = [a["kind"] for a in m.get("alarms", [])]
    s["operator"] = [o["why"] for o in m.get("operator", [])]
    s["recoveries"] = [r["kind"] for r in m.get("recoveries", [])]
    s["skills"] = [(r["action"], bool(r["ok"]), round(r["t0"], 3), round(r["t1"], 3)) for r in m.get("skills", [])]
    return s


def job(a):
    _instrument()
    kind, name, seed, nth, lr = a
    w = time.time()
    if kind == "t304":
        from sixaxis.guard import CellFault
        from sixaxis.ordercell import run_order

        m = run_order(T304_PROGS[name], seed=seed, n_tray=3, T_m=15.0, faults=[CellFault("move", nth=nth)],
                      f001=lr, f002=False, f003=False, f005=False, f006=False, f013=False)
    else:
        from sixaxis.guard import run_guard_cell

        m = run_guard_cell(seed, "nominal" if kind == "nominal" else "move", guard=True, f001=lr, f002=False, f003=False,
                           f005=False, f006=False, f013=False)
    s = _slim(m)
    s.update(kind=kind, name=name, seed=seed, nth=nth, low_release=lr, wall=time.time() - w)
    return s


def jobs() -> list:
    js = [("t208d", "move", s, None, lr) for s in T208D_SEEDS for lr in (False, True)]
    for nm, n in T304_CASES:
        for seed in (n, n + 12):
            js += [("t304", nm, seed, n, lr) for lr in (False, True)]
    js += [("nominal", "nominal", s, None, lr) for s in NOMINAL_SEEDS for lr in (False, True)]
    return js


CACHE = Path("data/2026-12-08_F001.partial.jsonl")


def _key(j):
    return json.dumps(list(j), default=str)


def run(procs: int):
    """結果逐筆寫入 CACHE（中斷後重跑會跳過已完成的回合），全部完成後彙整成 OUT 並刪除 CACHE。"""
    js = jobs()
    done = {}
    if CACHE.exists():
        for ln in CACHE.read_text().splitlines():
            r = json.loads(ln)
            done[r["_key"]] = r
    todo = [j for j in js if _key(j) not in done]
    t0 = time.time()
    res = list(done.values())
    with Pool(procs) as p, CACHE.open("a") as fh:
        for i, (j, r) in enumerate(zip(todo, p.imap(job, todo, chunksize=1), strict=True)):
            r["_key"] = _key(j)
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            res.append(r)
            print(f"[{i + 1}/{len(todo)} {time.time() - t0:.0f}s] {r['kind']} {r['name']} s{r['seed']} "
                  f"{'low' if r['low_release'] else 'leg'} → {r['outcome']} T={r['makespan']:.2f} "
                  f"pr={[(x['cls'], x['mode'], x['grip_ok']) for x in r.get('pick_release', [])]}", flush=True)
    for r in res:
        r.pop("_key", None)
    res.sort(key=lambda r: (r["kind"], r["name"], r["seed"], r["low_release"]))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"numpy": np.__version__, "wall_total_s": time.time() - t0, "procs": procs,
                               "results": res}, ensure_ascii=False, default=str))
    CACHE.unlink(missing_ok=True)
    print("wrote", OUT, f"{time.time() - t0:.0f}s")


# ====================================================================== 重現檢查
def repro_job(a):
    from sixaxis.guard import run_guard_cell

    sc, seed, lr = a
    m = run_guard_cell(seed, sc, guard=True, f001=lr, f002=False, f003=False, f005=False, f006=False, f013=False)
    return {"scenario": sc, "seed": seed, "low_release": lr, "outcome": m["outcome"], "makespan": m["makespan"],
            "skills": [(r["action"], bool(r["ok"]), r["t0"], r["t1"]) for r in m["skills"]],
            "alarms": [a["kind"] for a in m["alarms"]], "n_correct": m["n_correct"]}


def repro(procs: int, ref="data/2026-12-06_T208d.json", out=Path("data/2026-12-08_F001_repro.json")):
    """T208d 報告重現（請以報告當時的 numpy 執行，見 CLAUDE.md）：
    推移 seed 1–11 以 low_release=False（舊行為）、標稱 seed 1–11 以預設 low_release=True（新行為），
    與 T208d JSON 的整合版回合逐項比較（結果、完工時間、技能序列與起訖時間、警報序列）。"""
    R = {(r["scenario"], r["seed"]): r for r in json.loads(Path(ref).read_text())["runs"] if r["guard"]}
    js = [("move", s, False) for s in range(1, 12)] + [("nominal", s, True) for s in range(1, 12)]
    t0 = time.time()
    with Pool(procs) as p:
        res = list(p.imap_unordered(repro_job, js, chunksize=1))
    rows = []
    for r in sorted(res, key=lambda r: (r["scenario"], r["seed"])):
        ref_r = R[(r["scenario"], r["seed"])]
        sk = [(x["action"], bool(x["ok"]), x["t0"], x["t1"]) for x in ref_r["skills"]]
        rows.append({**{k: r[k] for k in ("scenario", "seed", "low_release", "outcome", "makespan")},
                     "ref_outcome": ref_r["outcome"], "ref_makespan": ref_r["makespan"],
                     "same_outcome": r["outcome"] == ref_r["outcome"],
                     "same_makespan": r["makespan"] == ref_r["makespan"],
                     "same_skills": [list(x) for x in r["skills"]] == [list(x) for x in sk],
                     "same_alarms": r["alarms"] == [a["kind"] for a in ref_r["alarms"]]})
    out.write_text(json.dumps({"numpy": np.__version__, "ref": ref, "wall_s": time.time() - t0, "rows": rows},
                              ensure_ascii=False, indent=1))
    for r in rows:
        print(r["scenario"], r["seed"], r["outcome"], r["ref_outcome"], r["same_makespan"], r["same_skills"],
              r["same_alarms"])
    print("bitwise", sum(r["same_makespan"] and r["same_skills"] and r["same_alarms"] for r in rows), "/", len(rows),
          "numpy", np.__version__, f"{time.time() - t0:.0f}s")


# ====================================================================== 摘要
def pairs(res, kind):
    d = {}
    for r in res:
        if r["kind"] == kind:
            d.setdefault((r["name"], r["seed"]), {})[r["low_release"]] = r
    return [(k, v[False], v[True]) for k, v in sorted(d.items()) if False in v and True in v]


def same_run(a, b) -> bool:
    return (a["outcome"] == b["outcome"] and a["makespan"] == b["makespan"] and a["skills"] == b["skills"]
            and a["alarms"] == b["alarms"] and a["final"] == b["final"])


def summary(path=OUT) -> dict:
    D = json.loads(Path(path).read_text())
    res = D["results"]
    out = {"numpy": D["numpy"]}
    for kind in ("t208d", "t304", "nominal"):
        P = pairs(res, kind)
        tab = Counter()
        rows = []
        for (name, seed), a, b in P:
            tab[(a["outcome"], b["outcome"])] += 1
            low = [x for x in b["pick_release"] if x["mode"] == "low"]
            rows.append({"name": name, "seed": seed, "nth": a.get("nth"), "legacy": a["outcome"], "low": b["outcome"],
                         "identical": same_run(a, b), "n_low": len(low),
                         "pr_leg": [(x["cls"], x["mode"], x["grip_ok"], round(x["tilt_deg"], 1)) for x in a["pick_release"]],
                         "pr_low": [(x["cls"], x["mode"], x["grip_ok"], round(x["tilt_deg"], 1)) for x in b["pick_release"]],
                         "dT": b["makespan"] - a["makespan"],
                         "dist_leg": a.get("disturbed"), "dist_low": b.get("disturbed")})
        out[kind] = {"n": len(P), "transitions": {f"{k[0]}→{k[1]}": v for k, v in sorted(tab.items())},
                     "identical": sum(r["identical"] for r in rows), "rows": rows,
                     "success_leg": sum(a["outcome"] == "success" for _, a, _ in P),
                     "success_low": sum(b["outcome"] == "success" for _, _, b in P),
                     "silent_leg": sum(a["outcome"] == "silent" for _, a, _ in P),
                     "silent_low": sum(b["outcome"] == "silent" for _, _, b in P)}
    # 置中失敗事件（物件在指間 grip_ok 者）：張爪時最低點高度、重拍當下姿態
    ev = {"clear": [], "low": []}
    for r in res:
        if r["kind"] == "nominal":
            continue
        for x in r["pick_release"]:
            if x["grip_ok"]:
                ev["low" if r["low_release"] else "clear"].append(x)
    out["events"] = {}
    for k, xs in ev.items():
        out["events"][k] = {
            "n": len(xs),
            "tilt_in_hand": [round(x["tilt_deg"], 1) for x in xs],
            "release_h_mm": [round(x.get("gap_mm", x["z_low_mm"]), 1) for x in xs],
            "seen_tilt": [round(x.get("seen_tilt_deg", float("nan")), 1) for x in xs],
            "seen_from_grip_mm": [round(x.get("seen_from_grip_mm", float("nan")), 1) for x in xs],
            "seen_where": [x.get("seen_where") for x in xs],
        }
    miss = Counter()
    for r in res:
        if r["kind"] != "nominal" and not r["low_release"]:
            for x in r["pick_release"]:
                miss[("grip_ok" if x["grip_ok"] else "miss", "toppled" if x["tilt_deg"] > 5 else "upright")] += 1
    out["fail_types_legacy"] = {f"{a}/{b}": v for (a, b), v in sorted(miss.items())}
    # T304 舊行為 vs 報告 JSON（同 numpy 2.5.3 時應逐位元相同）
    ref = Path("data/2026-12-07_T304_faults.json")
    if ref.exists():
        R4 = {(r["name"], r["nth"], r["seed"]): r for r in json.loads(ref.read_text())["results"]
              if r.get("fault") == "move"}
        chk = []
        for r in res:
            if r["kind"] == "t304" and not r["low_release"] and (r["name"], r["nth"], r["seed"]) in R4:
                q = R4[(r["name"], r["nth"], r["seed"])]
                sk = [(x["action"], bool(x["ok"]), round(x["t0"], 3), round(x["t1"], 3)) for x in q["skills"]]
                chk.append({"name": r["name"], "nth": r["nth"], "outcome": r["outcome"], "ref": q["outcome"],
                            "same_makespan": r["makespan"] == q["makespan"],
                            "same_skills": [tuple(x) for x in r["skills"]] == sk})
        out["t304_repro"] = chk
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--repro", action="store_true", help="T208d 報告重現（numpy 2.4.6）")
    a = ap.parse_args()
    if a.repro:
        repro(a.procs)
        return
    if a.summary:
        print(json.dumps(summary(), ensure_ascii=False, indent=1, default=str))
        return
    run(a.procs)


if __name__ == "__main__":
    main()
