"""F004 修正驗證：預觸中止的抓取角排除（`CellConfig.ban_fix`，`f004=True/False`）。

配對比較（同一情境、同一故障亂數，只差 F004 旗標）：
  * T305b 隨機故障班次（飽和 T_a 15 s × λ_f 10/20 次/h × seed 1–3，30 分鐘）：F004 開 vs data/2026-12-09_T305b.json
    （T305b 報告＝F004 關；同 numpy 2.5.3）。迴歸案例＝λ_f = 20 seed 1（T305b §7.1）。
  * T208d 取料前推移 seed 1–44、T304 推移（P1 nth 1、P7 nth 1–5，seed = nth / nth + 12 / nth + 24）：
    f003=False、f004=True vs data/2026-12-08_F002.json 的 f002=True 臂（F004 前、F003 前）。
  * 驗證：f004=False 以新程式重跑 T208d seed 2、6 與 T304 P7 seed 25，須與 F002 JSON 逐位元相同（kind=verify）。
每回合快取 data/f004_runs/<key>.json（不入庫），彙總寫 data/2026-12-09_F004.json。

用法：PYTHONPATH=.:scripts python3 scripts/f004_report.py [--procs 3]
      PYTHONPATH=.:scripts python3 scripts/f004_report.py --summary
      PYTHONPATH=.:scripts python3 scripts/f004_report.py --cf      （反事實：預觸停止是否必要，寫 data/<TAG>_cf.json）
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

TAG = "2026-12-09_F004"
OUT = Path("data") / f"{TAG}.json"
CACHE = Path("data/f004_runs")
T305B = Path("data/2026-12-09_T305b.json")
F002 = Path("data/2026-12-08_F002.json")
T304_PROGS = {"P1": "把紅色物件放到料箱 A，然後幫 CNC 上料 3 件", "P7": "Sort all objects while machining 4 parts"}
T304_CASES = [("P1", 1)] + [("P7", n) for n in range(1, 6)]
VERIFY = [("t208d", "move", 2, None), ("t208d", "move", 6, None), ("t304", "P7", 25, 1)]


def jobs() -> list:
    js = [("shift", c, s, None, True) for c in ("r20", "r10") for s in (1, 2, 3)]
    js += [("t208d", "move", s, None, True) for s in range(1, 45)]
    for nm, n in T304_CASES:
        js += [("t304", nm, seed, n, True) for seed in (n, n + 12, n + 24)]
    js += [("verify", k, s, n, False) for k, s, n in [(f"{a}:{b}", c, d) for a, b, c, d in VERIFY]]
    return js


def _key(j) -> str:
    kind, name, seed, nth, f4 = j
    return f"{kind}_{name.replace(':', '-')}_s{seed}_n{nth}_f{int(f4)}"


def _slim_cell(m: dict) -> dict:
    keep = ("seed", "scenario", "outcome", "success", "n_correct", "n_items", "makespan", "tree_status",
            "pick_release", "final", "faults", "pretouch", "bans")
    s = {k: m[k] for k in keep if k in m}
    s["alarms"] = [a["kind"] for a in m.get("alarms", [])]
    s["operator"] = [o["why"] for o in m.get("operator", [])]
    s["recoveries"] = [r["kind"] for r in m.get("recoveries", [])]
    s["skills"] = [(r["action"], bool(r["ok"]), round(r["t0"], 3), round(r["t1"], 3)) for r in m.get("skills", [])]
    return s


def job(j):
    out = CACHE / f"{_key(j)}.json"
    if out.exists():
        return json.loads(out.read_text())
    kind, name, seed, nth, f4 = j
    w = time.time()
    if kind == "shift":
        from sixaxis.shift import ShiftConfig
        from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

        rate = {"r10": 10.0, "r20": 20.0}[name]
        c = ShiftFaultCell(scfg=ShiftConfig(seed=seed, T_a=15.0, T_shift=1800.0, ban_fix=f4, seg_fix=False, contact_fix=False, deadlock_fix=False),
                           fcfg=FaultConfig(rate_h=rate))
        try:
            m = c.run()
            m["skill_log"] = [{k: v for k, v in r.items() if isinstance(v, (int, float, str, bool, type(None)))}
                              for r in c.skill_log]
            m["m_events"] = [dict(e) for e in c.m.events]
            m["t0"] = c.t0
        finally:
            c.close()
        m.update(cond=name, rate=rate)
    else:
        from sixaxis.guard import CellFault, run_guard_cell
        from sixaxis.ordercell import run_order

        base = name.split(":")[-1]
        if kind == "t304" or base.startswith("P"):
            m = run_order(T304_PROGS[base], seed=seed, n_tray=3, T_m=15.0, faults=[CellFault("move", nth=nth)],
                          f003=False, f004=f4, f005=False, f006=False, f013=False)
        else:
            m = run_guard_cell(seed, "move", guard=True, f003=False, f004=f4, f005=False, f006=False, f013=False)
        m = _slim_cell(m)
    m.update(kind=kind, name=name, seed=seed, nth=nth, f004=f4, wall=time.time() - w, numpy=np.__version__)
    CACHE.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, ensure_ascii=False, default=float))
    return m


def run(procs: int):
    js = jobs()
    todo = [j for j in js if not (CACHE / f"{_key(j)}.json").exists()]
    print(len(js), "jobs,", len(todo), "to run", flush=True)
    t0 = time.time()
    with Pool(procs) as p:
        for i, r in enumerate(p.imap_unordered(job, todo, chunksize=1)):
            print(f"[{i + 1}/{len(todo)} {time.time() - t0:.0f}s] {r['kind']} {r['name']} s{r['seed']} "
                  f"f004={r['f004']} wall={r['wall']:.0f}s", flush=True)


# ====================================================================== 彙總
def _f002_ref() -> dict:
    D = json.loads(F002.read_text())
    return {(r["kind"], r["name"], r["seed"]): r for r in D["results"] if r["f002"] and r["kind"] in ("t208d", "t304")}


def _cell_row(r: dict) -> dict:
    st = [p for p in r.get("pretouch", []) if p.get("stopped")]
    return {"outcome": r["outcome"], "success": r["outcome"] == "success",  # 與 F002 報告相同的判據
            "n_correct": r.get("n_correct"), "n_items": r.get("n_items"),
            "makespan": r["makespan"], "stops": len(st), "pick_fail": r["alarms"].count("pick_fail"),
            "operator": r["operator"], "skills": r["skills"]}


def summarize() -> dict:
    from scipy.stats import binomtest
    from t305b_report import summarize as t305b_summary

    runs = {}
    for j in jobs():
        p = CACHE / f"{_key(j)}.json"
        if p.exists():
            runs[_key(j)] = json.loads(p.read_text())
    out: dict = {"tag": TAG, "numpy": np.__version__, "n_runs": len(runs)}

    # ---- (1) 班次：F004 vs T305b
    T = json.loads(T305B.read_text())
    old = {(r["cond"], r["seed"]): r for r in T["runs"]}
    new = {(r["cond"], r["seed"]): r for r in runs.values() if r["kind"] == "shift"}
    rows = []
    for k in sorted(new):
        a, b = old[k], new[k]
        row = {"cond": k[0], "seed": k[1]}
        for nm, r in (("old", a), ("new", b)):
            row[nm] = {"finished": r["finished"], "sorted": r["sorted"], "pretouch_stops": r["pretouch_stops"],
                       "pick_fail": sum(1 for x in r["alarms"] if x["kind"] == "pick_fail"),
                       "operator": [o["why"] for o in r["operator"]], "downtime": r["downtime"],
                       "availability": r["availability"], "scrapped": r["scrapped"],
                       "removed": [(x["cls"], x["why"]) for x in r["removed"]],
                       "audit_bad": len(r["audit_bad"]), "abnormal_end": len(r["final_audit"]["abnormal"]),
                       "bans": [{k2: v for k2, v in x.items() if k2 != "pts"} for x in r.get("bans", [])]}
        # 第一個差異時刻（技能紀錄）
        sa, sb = a["skill_log"], b["skill_log"]
        n_same = next((i for i, (x, y) in enumerate(zip(sa, sb, strict=False)) if x != y), min(len(sa), len(sb)))
        row["first_diff_t"] = (sb[n_same]["t0"] - b["t0"]) if n_same < len(sb) else None
        rows.append(row)
    sumo = t305b_summary([r for r in T["runs"]])
    nom = [r for r in T["runs"] if r["cond"] == "nominal"]
    sumn = t305b_summary(nom + list(new.values()))
    out["shift"] = {"rows": rows, "old_summary": sumo["conds"], "new_summary": sumn["conds"], "T_c": sumo["T_c"]}

    # ---- (2) T208d / T304 推移：F004 vs F002
    ref = _f002_ref()
    pairs = []
    for r in runs.values():
        if r["kind"] not in ("t208d", "t304"):
            continue
        o = ref[(r["kind"], r["name"], r["seed"])]
        pairs.append({"kind": r["kind"], "name": r["name"], "seed": r["seed"], "nth": r["nth"],
                      "old": _cell_row(o), "new": _cell_row(r),
                      "identical": o["skills"] == [list(x) for x in r["skills"]] and o["makespan"] == r["makespan"],
                      "bans": r.get("bans", [])})
    pairs.sort(key=lambda p: (p["kind"], p["name"], p["seed"]))
    b = sum(1 for p in pairs if p["old"]["success"] and not p["new"]["success"])
    c = sum(1 for p in pairs if not p["old"]["success"] and p["new"]["success"])
    out["cells"] = {
        "pairs": pairs, "n": len(pairs),
        "success_old": sum(p["old"]["success"] for p in pairs), "success_new": sum(p["new"]["success"] for p in pairs),
        "mcnemar_b_c": [b, c], "mcnemar_p": float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0,
        "identical": sum(p["identical"] for p in pairs),
        "with_stops": sum(1 for p in pairs if p["old"]["stops"] or p["new"]["stops"]),
        "pick_fail_old": sum(p["old"]["pick_fail"] for p in pairs), "pick_fail_new": sum(p["new"]["pick_fail"] for p in pairs),
        "ban_events": {ev: sum(1 for p in pairs for x in p["bans"] if x["ev"] == ev)
                       for ev in ("add", "expire", "skip", "escalate")},
    }
    # ---- (3) 驗證：f004=False 新程式 vs F002 JSON
    ver = []
    for r in runs.values():
        if r["kind"] != "verify":
            continue
        k0, nm = r["name"].split(":")
        o = ref[(k0, nm, r["seed"])]
        ver.append({"case": r["name"], "seed": r["seed"],
                    "identical": o["skills"] == [list(x) for x in r["skills"]] and o["makespan"] == r["makespan"]
                    and o["outcome"] == r["outcome"]})
    out["verify"] = ver
    OUT.write_text(json.dumps(out, ensure_ascii=False, default=float))
    print("wrote", OUT)
    return out


# ====================================================================== 反事實（預觸停止是否必要）
def cf_job(mode: str) -> dict:
    """迴歸案例（F004 關＝T305b 行為）：mode='actual' 不改；mode='cf' 只對藍色件（body 68）152.4–152.7 s 開始的那次取料
    關閉預觸停止與閉合前指間檢查，量測指墊與各零件的接觸、物件結果、後續警報與人員處置（真值只用於量測）。"""
    import pybullet as pb

    import sixaxis.taskcell as TC
    from sixaxis.gripper import FINGER_LINKS
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig, ShiftFaultCell

    out: dict = {"mode": mode, "events": []}
    contacts: list = []
    jaw = TC.jaw_verdict

    class CF(ShiftFaultCell):
        _cf = False

        def _pt_sample(self, pt):
            if self._cf:
                pt["n_pos"] = -10**9  # 不讓預觸觸發
            return super()._pt_sample(pt)

        def _pick_bench(self, det, it):
            t = self.t - self.t0
            pre = None
            if 150 < t < 175:  # 規劃當下的相機偵測（cls, xy, 像素數）與 T111 候選（未扣排除），只讀
                pre = {"det_xy": [float(v) for v in det.xy], "det_npx": int(det.n_px),
                       "dets": [(d.cls, [float(v) for v in d.xy], int(d.n_px)) for d in self.dets],
                       "det_geom": [(d.cls, float(d.yaw), float(d.w), float(d.l)) for d in self.dets],
                       "cands": [(float(g.psi), float(g.clearance))
                                 for g in TC.grasp_candidates(det, self._grasp_others(det))],
                       "bad_psi": [list(b[:3]) for b in it.bad_psi], "fails": it.fails}
            self._cf = mode == "cf" and it.body == 68 and 152.4 < t < 152.7
            if self._cf:
                TC.jaw_verdict = lambda j: {"ok": True, "why": None, "bypassed": True}
            try:
                r = super()._pick_bench(det, it)
            finally:
                TC.jaw_verdict = jaw
                self._cf = False
            if 150 < t < 175:
                st = {}
                for b in (68, 75):
                    if b in self.s.wc.parts:
                        p, q = pb.getBasePositionAndOrientation(b, physicsClientId=self.s.cid)
                        R = np.array(pb.getMatrixFromQuaternion(q)).reshape(3, 3)
                        st[b] = {"xy": [float(p[0]), float(p[1])], "z": float(p[2]),
                                 "tilt": float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))}
                last = self.pretouch_log[-1] if self.pretouch_log else None
                out["events"].append({"t": t, "cls": it.cls, "body": it.body, "ok": bool(r[0]), "psi": float(r[1]),
                                      "aborted": bool(self._aborted), "state": st, **(pre or {}),
                                      "pretouch": {k: v for k, v in last.items() if not isinstance(v, (list, dict))}
                                      if last is not None and last["t"] >= self.t0 + t - 1e-9 else None,
                                      "pick_release": self.pick_release[-1] if self.pick_release else None})
            return r

    c = CF(scfg=ShiftConfig(seed=1, T_a=15.0, T_shift=200.0, ban_fix=False, seg_fix=False, contact_fix=False, deadlock_fix=False), fcfg=FaultConfig(rate_h=20.0))
    inner = c.s.wc.pre_step

    def hook():
        inner()
        t = c.t - c.t0
        if 152.4 < t < 156.0:
            for lk in FINGER_LINKS:
                for cp in pb.getContactPoints(c.s.sim.id, -1, lk, -1, physicsClientId=c.s.cid):
                    if cp[2] in c.s.wc.parts:
                        contacts.append((t, cp[2], lk, cp[9]))

    c.s.wc.pre_step = hook
    try:
        m = c.run()
    finally:
        c.close()
    out["operator"] = [{k: v for k, v in o.items() if k in ("t", "why", "cls")} for o in m["operator"]]
    out["alarms"] = [{k: v for k, v in a.items() if k in ("t", "kind", "cls", "skill")} for a in m["alarms"]
                     if a["t"] > 150]
    out["removed"] = m["removed"]
    out["contacts"] = {str(b): {"n": sum(1 for x in contacts if x[1] == b),
                                "fn_max": max(x[3] for x in contacts if x[1] == b),
                                "t_first": min(x[0] for x in contacts if x[1] == b)}
                       for b in sorted({x[1] for x in contacts})}
    out["numpy"] = np.__version__
    return out


def counterfactual(procs: int):
    with Pool(min(procs, 2)) as p:
        res = p.map(cf_job, ["actual", "cf"])
    Path("data", f"{TAG}_cf.json").write_text(json.dumps({r["mode"]: r for r in res}, ensure_ascii=False,
                                                         default=float))
    print("wrote", f"data/{TAG}_cf.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--cf", action="store_true", help="反事實：迴歸案例藍色件那次下降不停止")
    a = ap.parse_args()
    if a.cf:
        counterfactual(a.procs)
        raise SystemExit
    if not a.summary:
        run(a.procs)
    summarize()
