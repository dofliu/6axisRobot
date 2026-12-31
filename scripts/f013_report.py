"""F013 接觸中止後手臂停在低處：評估。

  PYTHONPATH=. python3 scripts/f013_report.py --bench     # 受控試驗台：零件離護欄的距離掃描 × 三種設定
  PYTHONPATH=. python3 scripts/f013_report.py --forced    # 在指定運動中強制接觸中止（檢查恢復流程）
  PYTHONPATH=. python3 scripts/f013_report.py --cells     # T607 的班次重跑（numpy 2.5.3，與 T607 相同）
  PYTHONPATH=. python3 scripts/f013_report.py --analyse   # → docs/test-reports/data/<TAG>.json

設定
  old      修正前（`contact_fix=False`，T607 以前）
  retreat  只有退離與清點修正（抓取檢查仍為舊版）——驗證「真的碰到了」時能不能恢復
  fix      全部（預設）

事先判準（2026-12-31，正式評估前提交；提交前看過：紅／綠件離護欄 0.3、1、2 mm 的 6 個試驗、紅件 0.3 mm 在
三種設定的 4 個試驗、修正後的 8 個強制接觸案例（30 s 版），以及原事件的紀錄）
  J1 試驗台：old 至少重現一次「抬升碰護欄 → 誤報遺失」；retreat 與 fix 的誤報遺失、好零件報廢都是 0，手臂不會停在低處。
  J2 強制接觸：每一個（運動 × 物件狀態）都能退離；沒有誤報遺失；零件最後完成分類／補料，或以正確原因升級。
  J3 班次：原事件班次（C_both 種子 2）沒有 `COLLISION` 造成的誤報；其餘沒有接觸事件的班次，完工時刻、技能紀錄、
     警報與稽核和 T607 逐位元相同。

看到第一版結果後的修改（判準不變）：第一版的閉合掃過檢查在垂直方向沿用 4 mm 餘裕，試驗台的 J1 成立，但綠圓柱靠護欄
（指墊下緣高出護欄約 3 mm，本來就抓得到）的 14 個試驗由「完成」變成「不能抓、請人員移開」。改為 `SWEEP_DZ` 2 mm 後，
fix 的試驗台、全部強制接觸與全部班次重跑；第一版的結果留在 JSON 的 `v1`。另加一個事後項目 J4：
fix 的完成件數在每個（零件、護欄、距離）組合都不少於 old。
第二版的強制接觸 J2 不成立：零件已放進料箱／料盤、手臂上升離開時接觸，技能被當成失敗，下一次清點誤報遺失（2/17）。
改為退離後視同完成這段上升（`guard.PLACED_UP`），強制接觸全部重跑並加入 vise_up、pallet_up；第二版的結果留在 `forced_v2`。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

TAG = "2026-12-31_F013"
OUT = Path("docs/test-reports/data") / f"{TAG}.json"
CACHE = Path(os.environ.get("F013_CACHE", "data/f013_runs"))
OLD = Path("data/t607_runs")
MODES = ("old", "retreat", "fix")
HX = {"red": 0.025, "blue": 0.020, "green": 0.025}
HY = {"red": 0.025, "blue": 0.030, "green": 0.025}
GAPS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 2.0, 5.0, 15.0, 27.0, 32.0)  # 零件邊緣離護欄內面 [mm]
CELLS = [("C_both", 2), ("C_both", 1), ("C_k4", 2), ("B_tr180", 2), ("B_r40", 1), ("D_both", 1), ("A_Ta10Tm10", 1), ("base", 1)]
T_BENCH, T_FORCED = 75.0, 240.0  # [s]


def dump(name, obj):
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{name}.json").write_text(json.dumps(obj, default=float))


def load(name):
    f = CACHE / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def old_cands(c):
    """抓取檢查換回舊版（不看閉合掃過的區域）：只驗證退離與清點。"""
    from sixaxis.deadlock import analyse
    from sixaxis.sorting import grasp_candidates

    c._geo_cands = lambda det: grasp_candidates(det, c._grasp_others(det))
    return analyse


# ---------------------------------------------------------------------- 1. 試驗台
def watch(c):
    """只讀：手臂在帶上方低處（TCP < 0.20 m）沒有移動的最長時間；抓取時與抬升時的護欄接觸。"""
    st = {"t_low": 0.0, "max_low": 0.0, "p": None, "k": 0, "rail": 0}
    inner = c.s.wc.pre_step

    def pre():
        inner()
        st["k"] += 1
        if st["k"] % 20:
            return
        p = c.s.g.tcp_pos()
        still = st["p"] is not None and np.linalg.norm(p - st["p"]) < 1e-4
        st["p"] = p
        st["t_low"] = st["t_low"] + 20 * c.s.dt if (still and p[2] < 0.20 and p[1] > 0.33) else 0.0
        st["max_low"] = max(st["max_low"], st["t_low"])

    c.s.wc.pre_step = pre
    return st


def bench_job(a):
    from sixaxis import scene as S
    from sixaxis.shiftfault import belt_cell

    cls, gap, side, mode = a
    d = gap * 1e-3
    y = S.BELT_Y1 - HY[cls] - d if side > 0 else S.BELT_Y0 + HY[cls] + d
    c = belt_cell([(cls, (S.STOP_X - 0.019 - HX[cls], y), 0.0)], T_shift=T_BENCH, rrt_time=0.3, contact_fix=mode != "old")
    if mode == "retreat":
        old_cands(c)
    st = watch(c)
    try:
        m = c.run()
        err = [(x["tag"], x.get("error")) for x in c.motion_log if x.get("error")]
        return {"cls": cls, "gap": gap, "side": side, "mode": mode, "errors": err, "calls": [o["why"] for o in c.operator],
                "alarms": [x["kind"] for x in c.alarms], "recov": [x["kind"] for x in c.recoveries], "scrapped": m["scrapped"],
                "done": m["sorted"] + sum(1 for r in c.skill_log if r["action"] == "refill" and r["ok"]),
                "max_low": st["max_low"], "audit_bad": len(m["audit_bad"]), "final_bad": len(m["final_audit"]["abnormal"]),
                "t_first_call": c.operator[0]["t"] - c.t0 if c.operator else None}
    finally:
        c.close()


# ---------------------------------------------------------------------- 2. 強制接觸
FORCED = [("sort", "approach0"), ("sort", "descend"), ("sort", "lift"), ("sort", "bin_down"), ("sort", "bin_up"),
          ("refill", "descend"), ("refill", "lift"), ("refill", "refill_down"), ("refill", "refill_up"),
          ("unload", "unload_down"), ("unload", "unload_up"), ("unload", "pallet_down"), ("load", "tray_down"), ("load", "tray_up"),
          ("load", "vise_down"), ("load", "vise_up"), ("unload", "pallet_up")]  # 最後兩個為看到第二版結果後加入


def forced_job(a):
    """第一次執行標籤為 tag 的運動時，在第 k 次碰撞檢查（每 50 ms）回報一次接觸（真實幾何沒有碰撞）。
    手臂、物件與夾爪都照常模擬，所以恢復流程面對的是真實的中止位置。"""
    from sixaxis import scene as S
    from sixaxis.shiftfault import belt_cell

    skill, tag, k, mode = a
    cls = "red" if skill in ("refill",) else "blue"
    y = (S.BELT_Y0 + S.BELT_Y1) / 2
    c = belt_cell([(cls, (S.STOP_X - 0.019 - HX[cls], y), 0.0)], T_shift=T_FORCED, T_m=20.0, rrt_time=2.0,
                  contact_fix=mode != "old")
    wc, ex = c.s.wc, c.ex
    real, run_one, st = wc.arm_collisions, ex.run_one, {"id": None, "n": 0, "fired": False, "t": None}

    def one(i, cmd):
        st["id"], st["n"] = cmd.get("id"), 0
        return run_one(i, cmd)

    def col(margin=0.0):
        if not st["fired"] and st["id"] == tag and c._cur_skill == skill:
            st["n"] += 1
            if st["n"] == k:
                st.update(fired=True, t=c.t)
                return ["forced"]
        return real(margin)

    ex.run_one, wc.arm_collisions = one, col
    w = watch(c)
    try:
        m = c.run()
        n_ok = {q: sum(1 for r in c.skill_log if r["action"] == q and r["ok"] and (st["t"] is None or r["t0"] > st["t"] - 60))
                for q in ("sort", "refill", "load", "unload")}
        return {"skill": skill, "tag": tag, "k": k, "mode": mode, "fired": st["fired"], "t_fire": st["t"],
                "calls": [o["why"] for o in c.operator], "alarms": [x["kind"] for x in c.alarms],
                "recov": [x["kind"] for x in c.recoveries], "scrapped": m["scrapped"], "finished": m["finished"],
                "sorted": m["sorted"], "n_ok": n_ok, "max_low": w["max_low"], "audit_bad": len(m["audit_bad"]),
                "final_bad": [x["why"] for x in m["final_audit"]["abnormal"]], "gripper": m["gripper_fault_end"]}
    finally:
        c.close()


# ---------------------------------------------------------------------- 3. 班次
def cell_job(a):
    import sys

    sys.path.insert(0, "scripts")
    import t607_whatif as T

    from sixaxis.whatif import run_physics

    name, seed = a
    nm = f"cell_{name}_s{seed}"
    if load(nm) is not None:
        return nm
    m = run_physics(T.scen(name), seed, contact_fix=True)
    dump(nm, m)
    print(nm, m["finished"], m["sorted"], round(m["wall"]), flush=True)
    return nm


SAME = ("fin_times", "finished", "sorted", "output", "skill_n", "skill_time", "alarms", "operator", "recoveries", "exchanges",
        "skill_log", "faults", "audit", "removed", "pallet", "t_end", "errors")


def norm(x):
    return json.loads(json.dumps(x, default=float))


def cells_summary() -> list[dict]:
    out = []
    for name, seed in CELLS:
        new, f = load(f"cell_{name}_s{seed}"), OLD / f"{name}_s{seed}.json"
        if new is None or not f.exists():
            continue
        o = json.loads(f.read_text())
        diff = [k for k in SAME if norm(o.get(k)) != norm(new.get(k))]
        row = {"case": name, "seed": seed, "identical": not diff, "diff": diff, "numpy": [o["numpy"], new["numpy"]]}
        for tag, r in (("old", o), ("new", new)):
            row[tag] = {k: r[k] for k in ("finished", "sorted", "output", "scrapped", "availability", "errors")} | {
                "calls": [[round(x["t"] - r["t0"], 1), x["why"]] for x in r["operator"]],
                "contact": [x for x in r["alarms"] if x["kind"] in ("contact", "start_blocked")],
                "audit_bad": len(r["audit_bad"]), "final_bad": len(r["final_audit"]["abnormal"]), "false_calls": false_calls(r)}
        out.append(row)
    return out


def judge(res: dict) -> dict:
    """事先判準（檔頭）的計算；看到結果前寫定。"""
    b, fx = res["bench_summary"], [r for r in res["forced"] if r["mode"] == "fix"]
    ev = next(c for c in res["cells"] if (c["case"], c["seed"]) == ("C_both", 2))
    rest = [c for c in res["cells"] if c is not ev]
    J1 = {"repro": b["old"]["false_lost"] > 0, "clean": all(b[m]["false_lost"] == b[m]["scrapped_lost"] == b[m]["stuck5"] == 0 for m in ("retreat", "fix"))}
    bad = [f"{r['skill']}/{r['tag']}/{r['k']}" for r in fx if r["fired"]
           and ("part_lost" in r["calls"] or r["final_bad"] or (r["max_low"] > 5.0 and "contact_stuck" not in r["calls"]))]
    J2 = {"n": sum(r["fired"] for r in fx), "bad": bad, "not_fired": [f"{r['skill']}/{r['tag']}/{r['k']}" for r in fx if not r["fired"]]}
    J3 = {"event_clean": "COLLISION" not in ev["new"]["errors"] or not ev["new"]["false_calls"],
          "changed": [f"{c['case']}_s{c['seed']}" for c in rest if not c["identical"] and "COLLISION" not in c["old"]["errors"]]}
    D = {(r["mode"], r["cls"], r["side"], r["gap"]): r["done"] for r in res["bench"]}
    less = [list(k[1:]) for k in D if k[0] == "fix" and D[k] < D[("old", *k[1:])]]
    return {"J4": {"less": less, "hold": not less}, "J1": J1 | {"hold": all(J1.values())}, "J2": J2 | {"hold": not bad and J2["n"] > 0},
            "J3": J3 | {"hold": bool(J3["event_clean"] and not J3["changed"])}}


def false_calls(r: dict) -> list:
    """有 `COLLISION` 中止的班次中，取料失敗警報後 60 s 內的零件遺失（取料端）／取料失敗呼叫（相對班次時間）。"""
    if "COLLISION" not in r["errors"]:
        return []
    t = [x["t"] for x in r["alarms"] if x["kind"] in ("contact", "pick_fail")]
    return [[round(x["t"] - r["t0"], 1), x["why"]] for x in r["operator"]
            if (x["why"] == "pick_failed" or (x["why"] == "part_lost" and x.get("src") == "bench"))
            and any(0 <= x["t"] - u <= 60 for u in t)]


def incidence() -> dict:
    """T607 的全部物理班次（修正前行為）中，`COLLISION` 中止的次數。"""
    R = [json.loads(f.read_text()) for f in sorted(OLD.glob("*_s*.json"))]
    R = [r for r in R if "errors" in r and "T_shift" in r]
    return {"shifts": len(R), "hours": sum(r["T_shift"] for r in R) / 3600, "collision": sum(r["errors"].count("COLLISION") for r in R),
            "deadlock_calls": sum(x["why"] == "grasp_deadlock" for r in R for x in r["operator"])}


def analyse() -> dict:
    B, Fo, C = load("bench"), load("forced"), cells_summary()
    res = {"tag": TAG, "numpy": np.__version__, "gaps": GAPS, "bench": B, "forced": Fo, "cells": C, "incidence": incidence(),
           "forced_v2": [{k: r[k] for k in ("skill", "tag", "k", "calls", "scrapped")} for r in json.loads((CACHE / "v2" / "forced.json").read_text())
                         if r["mode"] == "fix"]}
    if B:
        s = {}
        v1 = json.loads((CACHE / "v1" / "bench.json").read_text())
        res["v1"] = {"bench_done": sum(r["done"] > 0 for r in v1 if r["mode"] == "fix"),
                     "rows": [{k: r[k] for k in ("cls", "gap", "side", "done", "calls")} for r in v1 if r["mode"] == "fix"]}
        for m in MODES:
            x = [r for r in B if r["mode"] == m]
            s[m] = {"n": len(x), "collision": sum(any(e[1] == "COLLISION" for e in r["errors"]) for r in x),
                    "false_lost": sum("part_lost" in r["calls"] for r in x), "scrapped": sum(r["scrapped"] for r in x),
                    "scrapped_lost": sum(r["scrapped"] for r in x if "part_lost" in r["calls"] or "pick_failed" in r["calls"]),
                    "deadlock": sum("grasp_deadlock" in r["calls"] for r in x), "done": sum(r["done"] > 0 for r in x),
                    "max_low": max(r["max_low"] for r in x), "stuck5": sum(r["max_low"] > 5.0 for r in x)}
        res["bench_summary"] = s
    if Fo:
        res["forced_summary"] = {m: {"n": sum(r["mode"] == m for r in Fo), "fired": sum(r["fired"] for r in Fo if r["mode"] == m),
                                     "lost": sum("part_lost" in r["calls"] for r in Fo if r["mode"] == m),
                                     "scrapped": sum(r["scrapped"] for r in Fo if r["mode"] == m),
                                     "stuck5": sum(r["max_low"] > 5.0 for r in Fo if r["mode"] == m)} for m in ("old", "fix")}
    if B and Fo and C:
        res["judge"] = judge(res)
    if OUT.exists():  # 保留 pytest 結果與動畫資訊
        res = {k: v for k, v in json.loads(OUT.read_text()).items() if k not in res} | res
    OUT.write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    for k in ("bench", "forced", "cells", "analyse"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--modes", nargs="*", default=list(MODES), help="--bench 只重跑指定設定，其餘沿用快取")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    w = time.time()
    with Pool(a.procs, maxtasksperchild=4) as p:
        if a.bench:
            J = [(c, g, s, m) for m in a.modes for c in ("red", "green", "blue") for g in GAPS for s in (1, -1)]
            keep = [r for r in (load("bench") or []) if r["mode"] not in a.modes]
            R = keep + p.map(bench_job, J, chunksize=1)
            dump("bench", sorted(R, key=lambda r: MODES.index(r["mode"])))
        if a.forced:
            J = [(s, t, k, m) for m in ("old", "fix") for s, t in FORCED for k in ((1, 4) if t == "lift" else (1,))]
            dump("forced", p.map(forced_job, J, chunksize=1))
        if a.cells:
            p.map(cell_job, CELLS, chunksize=1)
    if a.analyse:
        r = analyse()
        print(json.dumps({k: r.get(k) for k in ("bench_summary", "forced_summary")}, indent=1))
        for c in r["cells"]:
            print(c["case"], c["seed"], "identical", c["identical"], c["diff"])
    print("wall", round(time.time() - w, 1))


if __name__ == "__main__":
    main()
