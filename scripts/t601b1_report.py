"""T601b1 報告資料：T005 夾持力轉折與 F003 鬆爪鎖死的 PyBullet vs MuJoCo vs 解析模型對照 → JSON＋圖。

量測（皆為實際執行；PyBullet 側為原 T005/F003 場景 `GraspScene`，MuJoCo 側為 `sixaxis.mjgrasp.MJGraspScene`，
兩者執行同一個指令序列：`mjgrasp.hold_slip`＝`graspsim.static_slip`、`graspsim.run_pick_lift`、`mjgrasp.release_seq`＝
`contactfix.release_trial(fix=False)`，序列等價由 tests/test_mjgrasp.py 以 PyBullet 逐位元比對）：
  A 靜態夾持力掃描（T005 §5.2 的 10 個 F）＋轉折細掃（1.200–1.300 N，步長 0.005）
  B MuJoCo 軟約束蠕滑：實測 vs `creep_prediction`（無擬合）；F、impratio、solref 時間常數、步長掃描
  C 動態快速抬升（T005 §5.3，0.5 s）
  D 標稱取放 40 N（T005 §5.1，三物件）
  E F003 鬆爪：4 物件 × 11 個 Δψ × 偏角 {0, 0.8, 1.6}°，放到底（z_rel = 0）
用法：PYTHONPATH=. python3 scripts/t601b1_report.py [YYYY-MM-DD] [--procs 4]   （約 2.5 分鐘／4 行程）
      --summary：不重跑，由既有 JSON 的逐筆 rows 重算彙總與圖
"""

from __future__ import annotations

import json
import multiprocessing as mp
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from sixaxis import mjgrasp as MG  # noqa: E402
from sixaxis.contactfix import bench_spec  # noqa: E402
from sixaxis.graspsim import run_pick_lift  # noqa: E402
from sixaxis.gripper import BLOCK, CUBE, CYLINDER, f_min  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TASK = "T601b1"
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DATE = args[0] if args else time.strftime("%Y-%m-%d")
PROCS = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 4
TAG = f"{DATE}_{TASK}"

MJV = list(MG.CONTACT)  # pyr, pyr_ns, ell, ell10, ell_ns, ell_tc4
ENGINES = ["pb"] + [f"mj:{c}" for c in MJV]
F_STAT = [0.5, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 2.0, 3.0]  # T005 §5.2
F_FINE = [round(1.2 + 0.005 * i, 3) for i in range(21)]
F_CREEP = [1.3, 1.5, 2.0, 2.4, 2.5, 3.0, 5.0, 10.0]
F_DYN = [1.0, 1.5, 1.6, 1.7, 1.8, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0]  # T005 §5.3 ∪ 細分
DPSI = [0.0, 45.0, 85.0, 95.0, 110.0, 135.0, 150.0, 165.0, 180.0, -135.0, -180.0]  # F003 §5.1
YAW = [0.0, 0.8, 1.6]
KINDS = ["block60", "cube", "block40", "cyl"]
DROP_MM = 20.0  # 1 s 內下滑 > 20 mm＝夾不住（物件脫出指墊或持續加速）
MU = MG.MU


def _scene(engine: str, spec, dt=1e-3, **kw):
    if engine == "pb":
        return MG.make_scene("pb", spec, dt=dt)
    return MG.make_scene("mj", spec, contact=engine.split(":")[1], dt=dt, **kw)


def job(t: dict) -> dict:
    k = t["kind"]
    t0 = time.perf_counter()
    if k == "hold":
        s = _scene(t["engine"], CUBE, dt=t.get("dt", 1e-3), **t.get("kw", {}))
        try:
            r = MG.hold_slip(s, t["F"])
            if t["engine"] != "pb":
                r.update(s.creep_prediction())
        finally:
            s.close()
        if not t.get("series"):
            r.pop("t"), r.pop("slip_series_mm")
    elif k == "lift":
        spec = {"cube50": CUBE, "block": BLOCK, "cyl": CYLINDER}[t["obj"]]
        s = _scene(t["engine"], spec)
        try:
            s, r = run_pick_lift(spec, force=t["F"], lift=0.15, T_lift=t["T"], scene=s)
        finally:
            s.close()
    elif k == "close":  # 閉合暫態：指最大速度、閉合後物件偏航（F003 前提：偏角是否保留）
        s = _scene(t["engine"], bench_spec(t["obj"]))
        try:
            if t["yaw"]:
                s.set_obj_yaw(t["yaw"])
            s.g.open()
            s.wait(0.3)
            s.g.close(40.0)
            vmax, smax = 0.0, 0.0
            for _ in range(500):
                s.step()
                if t["engine"] == "pb":
                    import pybullet as pb
                    v = abs(pb.getJointState(s.g.id, 8, physicsClientId=s.cid)[1])
                else:
                    v = abs(s.d.qvel[int(s.m.jnt_dofadr[s.g.jnt[0]])])
                vmax = max(vmax, v)
                smax = max(smax, float(np.mean(s.g.finger_pos())))
            q = s.g.obj_pose()[1]
            r = {"stroke_mm": float(np.mean(s.g.finger_pos()) * 1e3), "finger_vmax_m_s": vmax,
                 "stroke_max_mm": smax * 1e3,
                 "obj_yaw_deg": float(np.degrees(2 * np.arctan2(q[2], q[3])))}
        finally:
            s.close()
    elif k == "edges":  # 金字塔錐每個指墊接觸的邊力（鉛直對 0/1、水平對 2/3）
        s = MG.MJGraspScene(CUBE, contact=t["engine"].split(":")[1])
        MG.hold_slip(s, t["F"])
        mujoco.mj_forward(s.m, s.d)
        e = np.array([s.d.efc_force[s.d.contact[i].efc_address:s.d.contact[i].efc_address + 4]
                      for i, _k, _n in s.g._pad_obj()])
        r = {"edge_forces": e.tolist(), "vertical_neg_min": float(e[:, 1].min()),
             "horizontal_share": float(e[:, 2:].sum() / e.sum()), "n_contacts": len(e)}
    elif k == "decomp":  # 標稱 40 N 取放：抬升＋保持結束時物件相對 TCP 位移的逐軸分解
        s = _scene(t["engine"], CUBE)
        n0 = int(round(0.9 / s.dt))
        s, m = run_pick_lift(CUBE, force=40.0, lift=0.15, T_lift=1.0, scene=s)
        rel = np.array(s.rec["obj"]) - np.array(s.rec["tcp"])
        d = (rel[n0 + int(round(1.4 / s.dt)) - 1] - rel[n0 - 1]) * 1e3
        r = {"dxyz_mm": d.tolist(), "slip_lift_mm": m["slip_lift_mm"]}
        s.close()
    elif k == "release":
        s = _scene(t["engine"], bench_spec(t["obj"]))
        try:
            r = MG.release_seq(s, t["dpsi"], yaw_off_deg=t["yaw"])
        finally:
            s.close()
    else:
        raise ValueError(k)
    r.update({key: v for key, v in t.items() if key != "kw"})
    r.update(t.get("kw", {}))
    r["wall_s"] = time.perf_counter() - t0
    return r


def run_jobs(tasks: list[dict]) -> list[dict]:
    pb_t = [t for t in tasks if t["engine"] == "pb"]
    mj_t = [t for t in tasks if t["engine"] != "pb"]
    with mp.get_context("spawn").Pool(PROCS) as pool:
        res_pb = pool.map_async(job, pb_t, chunksize=1)
        res_mj = [job(t) for t in mj_t]  # MuJoCo 快：主行程跑
        out = res_pb.get() + res_mj
    return out


def threshold(rows: list[dict], key="slip_mm", lim=DROP_MM) -> float | None:
    """最小 F 使該 F 與所有更大的 F 都 < lim（夾住）；無則 None。"""
    rows = sorted(rows, key=lambda r: r["F"])
    for i, r in enumerate(rows):
        if all(x[key] < lim for x in rows[i:]):
            return r["F"]
    return None


CLOSE_TASKS = [{"kind": "close", "set": "close", "engine": e, "obj": "block60", "yaw": y}
               for e in ("pb", "mj:pyr", "mj:ell") for y in (0.0, 0.4, 0.8, 1.2, 1.6)]
EXTRA_TASKS = ([{"kind": "edges", "set": "edges", "engine": "mj:pyr", "F": F} for F in (1.6, 2.0, 2.4, 2.5, 3.0)]
               + [{"kind": "decomp", "set": "decomp", "engine": e} for e in ("pb", "mj:pyr", "mj:ell_ns", "mj:ell_tc4")])


def main():
    if "--summary" in sys.argv:
        M = json.loads((DATA / f"{TAG}.json").read_text(encoding="utf-8"))
        if any("stroke_max_mm" not in r for r in sel(M, set="close")):  # 補記閉合峰值行程
            M["rows"] = [r for r in M["rows"] if r["set"] != "close"]
        for st, tk in (("close", CLOSE_TASKS), ("edges", EXTRA_TASKS)):  # 第一次執行後補做的量測
            if not sel(M, set=st):
                M["rows"] += run_jobs(tk)
        summarize(M)
        (DATA / f"{TAG}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False), encoding="utf-8")
        figures(M)
        print(json.dumps(M["summary"]["f003"]["pb"], indent=1, ensure_ascii=False)[:3000])
        return
    t_start = time.perf_counter()
    M = {"date": DATE, "task": TASK,
         "versions": {"python": platform.python_version(), "numpy": np.__version__, "mujoco": mujoco.__version__,
                      "pybullet": version("pybullet")},
         "params": {"mu": MU, "mass_kg": CUBE.mass, "f_min_static_N": f_min(CUBE.mass, MU), "drop_mm": DROP_MM,
                    "contact_variants": MG.CONTACT, "tc0": MG.TC0, "kp_finger": MG.KP_F, "kv_finger": MG.KV_F,
                    "F_STAT": F_STAT, "F_FINE": F_FINE, "F_CREEP": F_CREEP, "F_DYN": F_DYN, "DPSI": DPSI,
                    "YAW": YAW, "KINDS": KINDS}}
    tasks = []
    for e in ENGINES:
        tasks += [{"kind": "hold", "set": "stat", "engine": e, "F": F} for F in F_STAT]
        tasks += [{"kind": "hold", "set": "fine", "engine": e, "F": F} for F in F_FINE]
        tasks += [{"kind": "lift", "set": "dyn", "engine": e, "F": F, "obj": "cube50", "T": 0.5} for F in F_DYN]
        tasks += [{"kind": "lift", "set": "nom", "engine": e, "F": 40.0, "obj": o, "T": 1.0}
                  for o in ("cube50", "block", "cyl")]
    tasks += [{"kind": "hold", "set": "fine_dt", "engine": "pb", "F": F, "dt": 5e-4} for F in F_FINE]
    for e in ("mj:pyr", "mj:ell", "mj:ell10", "mj:ell_tc4", "mj:pyr_ns", "mj:ell_ns"):
        tasks += [{"kind": "hold", "set": "creep", "engine": e, "F": F} for F in F_CREEP]
    tasks += [{"kind": "hold", "set": "impratio", "engine": "mj:ell", "F": 3.0, "kw": {"impratio": ir}}
              for ir in (1.0, 2.0, 5.0, 10.0, 20.0)]
    tasks += [{"kind": "hold", "set": "tc", "engine": "mj:ell", "F": 3.0, "kw": {"tc": tc}}
              for tc in (0.004, 0.01, 0.02, 0.04)]
    for e in ("mj:pyr", "mj:ell"):
        tasks += [{"kind": "hold", "set": "dt", "engine": e, "F": 3.0, "dt": dt} for dt in (1e-3, 5e-4, 2.5e-4)]
    tasks += [{"kind": "hold", "set": "series", "engine": e, "F": F, "series": True}
              for e in ("pb", "mj:pyr", "mj:ell", "mj:ell10", "mj:ell_ns") for F in (1.2, 1.3, 2.0)]
    for e in ("pb", "mj:pyr", "mj:ell"):
        tasks += [{"kind": "release", "set": "f003", "engine": e, "obj": k, "dpsi": d, "yaw": y}
                  for k in KINDS for d in DPSI for y in YAW]
    tasks += CLOSE_TASKS + EXTRA_TASKS
    print(f"{len(tasks)} jobs …", flush=True)
    rows = run_jobs(tasks)
    M["rows"] = rows
    M["wall_s"] = time.perf_counter() - t_start
    summarize(M)
    (DATA / f"{TAG}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False), encoding="utf-8")
    figures(M)
    print(json.dumps(M["summary"], indent=1, ensure_ascii=False)[:6000])
    print(f"wall {M['wall_s']:.1f} s")


def sel(M, **kw):
    return [r for r in M["rows"] if all(r.get(k) == v for k, v in kw.items())]


def summarize(M):
    S = {}
    fmin = M["params"]["f_min_static_N"]
    # A 靜態
    S["static"] = {e: {f"{r['F']:g}": {"slip_mm": r["slip_mm"], "v_late_mm_s": r["v_late_mm_s"]}
                       for r in sorted(sel(M, set="stat", engine=e), key=lambda r: r["F"])} for e in ENGINES}
    t005 = json.loads((DATA / "2026-11-03_T005_metrics.json").read_text(encoding="utf-8"))
    ref = {f"{r['F_N']:g}": r["drop_mm"] for r in t005["static_sweep"]["rows"]}
    pb = S["static"]["pb"]
    S["static_t005_repro_max_abs_mm"] = max(abs(pb[k]["slip_mm"] - ref[k]) for k in ref)
    thr = {e: threshold(sel(M, set="fine", engine=e)) for e in ENGINES}
    thr["pb_dt0.5ms"] = threshold(sel(M, set="fine_dt", engine="pb"))
    S["threshold_N"] = thr
    first = {e: min((r["F"] for r in sel(M, set="fine", engine=e) if r["slip_mm"] < DROP_MM), default=None)
             for e in ENGINES}
    first["pb_dt0.5ms"] = min((r["F"] for r in sel(M, set="fine_dt", engine="pb") if r["slip_mm"] < DROP_MM),
                              default=None)
    S["threshold_first_N"] = first  # 第一個夾得住的 F（與 F* 不同＝轉折帶內非單調）
    S["fine_drops_above_first"] = {
        e: sum(1 for r in sel(M, set="fine" if e != "pb_dt0.5ms" else "fine_dt", engine=e.split("_dt")[0])
               if first[e] is not None and r["F"] > first[e] and r["slip_mm"] >= DROP_MM)
        for e in first}
    S["threshold_err_pct"] = {e: (v - fmin) / fmin * 100 if v is not None else None for e, v in thr.items()}
    # 夾得住時（F ≥ 1.6）的滑移：PB ≈ 0、MJ 蠕滑
    S["slip_hold_1s_mm"] = {e: {f"{F:g}": S["static"][e][f"{F:g}"]["slip_mm"] for F in (1.6, 2.0, 3.0)} for e in ENGINES}
    # B 蠕滑預測
    cr = []
    for r in sel(M, set="creep"):
        if r.get("v_pred_mm_s") is None:
            continue
        cr.append({"engine": r["engine"], "F": r["F"], "v_meas": r["v_late_mm_s"], "v_pred": r["v_pred_mm_s"],
                   "err_pct": (r["v_late_mm_s"] - r["v_pred_mm_s"]) / r["v_pred_mm_s"] * 100, "rows": r["rows"],
                   "slip_mm": r["slip_mm"]})
    S["creep"] = sorted(cr, key=lambda c: (c["engine"], c["F"]))

    def max_err(f):
        v = [abs(c["err_pct"]) for c in cr if f(c)]
        return max(v) if v else None

    S["creep_err_max_pct"] = {
        "ell (all F)": max_err(lambda c: c["engine"] == "mj:ell"),
        "ell10 (all F)": max_err(lambda c: c["engine"] == "mj:ell10"),
        "ell_tc4 (all F)": max_err(lambda c: c["engine"] == "mj:ell_tc4"),
        "pyr F >= 2 F_min": max_err(lambda c: c["engine"] == "mj:pyr" and c["F"] >= 2 * fmin),
        "pyr F < 2 F_min": max_err(lambda c: c["engine"] == "mj:pyr" and c["F"] < 2 * fmin),
    }
    S["noslip_v_max_mm_s"] = {e: max(abs(r["v_late_mm_s"]) for r in sel(M, set="creep", engine=e)
                                     if r["F"] >= 2 * fmin) for e in ("mj:pyr_ns", "mj:ell_ns")}
    S["pyr_ns_below_2fmin"] = {f"{r['F']:g}": r["v_late_mm_s"] for r in sel(M, set="creep", engine="mj:pyr_ns")
                               if r["F"] < 2 * fmin}
    S["impratio"] = [{"impratio": r["impratio"], "v_meas": r["v_late_mm_s"], "v_pred": r["v_pred_mm_s"]}
                     for r in sorted(sel(M, set="impratio"), key=lambda r: r["impratio"])]
    S["tc"] = [{"tc": r["tc"], "v_meas": r["v_late_mm_s"], "v_pred": r["v_pred_mm_s"]}
               for r in sorted(sel(M, set="tc"), key=lambda r: r["tc"])]
    S["dt"] = [{"engine": r["engine"], "dt": r["dt"], "v_meas": r["v_late_mm_s"], "v_pred": r["v_pred_mm_s"]}
               for r in sorted(sel(M, set="dt"), key=lambda r: (r["engine"], -r["dt"]))]
    # C 動態
    dyn = {}
    for e in ENGINES:
        rr = sorted(sel(M, set="dyn", engine=e), key=lambda r: r["F"])
        base = rr[-1]["slip_lift_mm"]
        for r in rr:
            r["excess_mm"] = r["slip_lift_mm"] - base
        dyn[e] = {"rows": [{"F": r["F"], "slip_mm": r["slip_lift_mm"], "held": r["held"], "z_gain_mm": r["z_gain_mm"],
                            "excess_mm": r["excess_mm"]} for r in rr],
                  "a_peak": rr[0]["a_peak_ms2"], "baseline_mm": base,
                  "F_held_t005": threshold([{"F": r["F"], "s": 0.0 if r["held"] else 1.0} for r in rr], "s", 0.5),
                  "F_knee": threshold([{"F": r["F"], "x": r["excess_mm"]} for r in rr], "x", 2.0)}
    a = dyn["pb"]["a_peak"]
    S["dynamic"] = dyn
    S["f_min_dynamic_N"] = f_min(CUBE.mass, MU, a)
    # D 標稱
    S["nominal"] = {e: {r["obj"]: {k: r[k] for k in ("fL_N", "fR_N", "finger_stroke_mm", "slip_lift_mm", "held",
                                                    "z_gain_mm", "release_drift_mm", "tilt_deg")}
                        for r in sel(M, set="nom", engine=e)} for e in ENGINES}
    # E F003
    f3 = {}
    for e in ("pb", "mj:pyr", "mj:ell"):
        rr = sel(M, set="f003", engine=e)
        by = {}
        for d in DPSI:
            x = [r for r in rr if r["dpsi"] == d]
            by[f"{d:g}"] = {"n": len(x), "stale": sum(r["n_stale"] > 0 for r in x),
                            "both": sum(r["both_pads"] for r in x), "locked": sum(r["locked"] for r in x),
                            "drag_gt1": sum((not r["locked"]) and r["obj_dxy_mm"] > 1.0 for r in x),
                            "max_drag_mm": max((r["obj_dxy_mm"] for r in x if not r["locked"]), default=0.0),
                            "max_angle": max(r["max_angle_deg"] for r in x)}
        f3[e] = {"by_dpsi": by, "n": len(rr), "locked": sum(r["locked"] for r in rr),
                 "stale": sum(r["n_stale"] > 0 for r in rr),
                 "max_angle_deg": max(r["max_angle_deg"] for r in rr),
                 "max_drag_mm": max((r["obj_dxy_mm"] for r in rr if not r["locked"]), default=0.0),
                 "locked_by_kind": {k: sum(r["locked"] for r in rr if r["obj"] == k) for k in KINDS},
                 "stroke_hold_mm": {k: float(np.mean([r["stroke_hold_mm"] for r in rr if r["obj"] == k])) for k in KINDS}}
    pbr = sel(M, set="f003", engine="pb")
    big = [abs(((r["dpsi"] + 180) % 360) - 180) > 90 for r in pbr]
    # F003 預測 1：反向點只在 |Δψ| > 90° 出現（有反向點 ⇒ |Δψ| > 90°）
    f3["pb"]["stale_only_beyond_90"] = {"stale": sum(r["n_stale"] > 0 for r in pbr),
                                        "of_which_beyond_90": sum(r["n_stale"] > 0 and b for r, b in zip(pbr, big)),
                                        "trials_beyond_90": sum(big)}
    f3["pb"]["locked_need_both"] = all(r["both_pads"] for r in pbr if r["locked"])
    f3["pb"]["both_pads"] = sum(r["both_pads"] for r in pbr)
    f3["pb"]["one_pad"] = sum(r["n_stale"] > 0 and not r["both_pads"] for r in pbr)
    f3["pb"]["locked_one_pad"] = sum(r["locked"] and not r["both_pads"] for r in pbr)
    f3["pb"]["locked_by_yaw"] = {f"{y:g}": sum(r["locked"] for r in pbr if r["yaw"] == y) for y in YAW}
    f3["pb"]["min_locked_angle_deg"] = min(r["max_angle_deg"] for r in pbr if r["locked"])
    # 與 F003 報告的受控試驗快取（numpy 2.5.3）同條件比對
    bench = ROOT / "data" / "f003_runs" / "bench.json"
    if bench.exists():
        old = {(r["kind"], r["dpsi_deg"], r["yaw_off_deg"]): r for r in json.loads(bench.read_text())["rows"]
               if r["z_rel_mm"] == 0.0 and not r["fix"]}
        same, n = 0, 0
        for r in pbr:
            o = old.get((r["obj"], r["dpsi"], r["yaw"]))
            if o is not None:
                n += 1
                same += o["locked"] == r["locked"] and o["n_stale"] == r["n_stale"]
        f3["pb"]["f003_cache_match"] = {"n": n, "same_locked_and_stale": same}
    S["f003"] = f3
    S["close"] = {e: {f"{r['yaw']:g}": {k: r[k] for k in ("stroke_mm", "finger_vmax_m_s", "obj_yaw_deg", "stroke_max_mm")}
                      for r in sorted(sel(M, set="close", engine=e), key=lambda r: r["yaw"])}
                  for e in ("pb", "mj:pyr", "mj:ell")}
    S["edges"] = {f"{r['F']:g}": {"vertical_neg_min": r["vertical_neg_min"], "horizontal_share": r["horizontal_share"]}
                  for r in sorted(sel(M, set="edges"), key=lambda r: r["F"])}
    S["decomp"] = {r["engine"]: {"dxyz_mm": r["dxyz_mm"], "slip_lift_mm": r["slip_lift_mm"]} for r in sel(M, set="decomp")}
    nom = {e: [S["nominal"][e][o] for o in ("cube50", "block", "cyl")] for e in ENGINES}
    geo = {"cube50": 15.0, "block": 10.0, "cyl": 15.0}
    S["penetration_mm"] = {e: {o: S["nominal"][e][o]["finger_stroke_mm"][0] - geo[o] for o in geo} for e in ENGINES}
    S["nominal_slip_range_mm"] = {e: [min(x["slip_lift_mm"] for x in v), max(x["slip_lift_mm"] for x in v)]
                                  for e, v in nom.items()}
    M["summary"] = S


def figures(M):
    S = M["summary"]
    fmin = M["params"]["f_min_static_N"]
    col = {"pb": "k", "mj:pyr": "tab:blue", "mj:pyr_ns": "tab:cyan", "mj:ell": "tab:orange", "mj:ell10": "tab:red",
           "mj:ell_ns": "tab:purple", "mj:ell_tc4": "tab:green"}
    # 1 靜態掃描＋細掃
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for e in ENGINES:
        rr = sorted(sel(M, set="stat", engine=e), key=lambda r: r["F"])
        ax[0].semilogy([r["F"] for r in rr], [max(r["slip_mm"], 1e-4) for r in rr], "o-", color=col[e], label=e, ms=4)
        rr = sorted(sel(M, set="fine", engine=e), key=lambda r: r["F"])
        ax[1].plot([r["F"] for r in rr], [r["slip_mm"] for r in rr], ".-", color=col[e], label=e)
    rr = sorted(sel(M, set="fine_dt", engine="pb"), key=lambda r: r["F"])
    ax[1].plot([r["F"] for r in rr], [r["slip_mm"] for r in rr], "x--", color="0.5", label="pb dt 0.5 ms")
    for a in ax:
        a.axvline(fmin, color="r", ls="--", lw=1)
    ax[0].set(xlabel="grip force F [N]", ylabel="slip in 1 s [mm]", title="Static hold (T005 §5.2): PyBullet vs MuJoCo")
    ax[1].set(xlabel="grip force F [N]", ylabel="slip in 1 s [mm]", title=f"Transition (analytic mg/2μ = {fmin:.3f} N)")
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_static.png", dpi=130)
    plt.close(fig)
    # 2 蠕滑預測
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for c in S["creep"]:
        if c["engine"].endswith("_ns"):  # noslip 後處理不適用軟約束式
            continue
        ok = not (c["engine"] == "mj:pyr" and c["F"] < 2 * fmin)
        ax[0].loglog(c["v_pred"], c["v_meas"], "o" if ok else "x", color=col[c["engine"]], ms=5)
    lim = [0.1, 30]
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set(xlabel="predicted creep m g / Σ(B/R)(u·z)² [mm/s]", ylabel="measured creep [mm/s]",
              title="MuJoCo soft-contact creep (x: pyr, F < 2F_min)")
    for e in ("mj:pyr", "mj:ell", "mj:ell10", "mj:ell_tc4", "mj:pyr_ns", "mj:ell_ns"):
        rr = sorted(sel(M, set="creep", engine=e), key=lambda r: r["F"])
        ax[1].semilogy([r["F"] for r in rr], [max(abs(r["v_late_mm_s"]), 1e-3) for r in rr], "o-", color=col[e], label=e, ms=4)
    ax[1].axvline(2 * fmin, color="r", ls=":", lw=1)
    ax[1].set(xlabel="grip force F [N]", ylabel="|creep| [mm/s]", title="Creep vs F (red: 2 F_min)")
    ax[1].legend(fontsize=7)
    ir = S["impratio"]
    ax[2].loglog([x["impratio"] for x in ir], [x["v_meas"] for x in ir], "o-", label="impratio (ell, F=3)")
    ax[2].loglog([x["impratio"] for x in ir], [x["v_pred"] for x in ir], "k+", ms=10)
    tc = S["tc"]
    ax[2].loglog([x["tc"] * 100 for x in tc], [x["v_meas"] for x in tc], "s-", label="solref tc ×100 s (ell, F=3)")
    ax[2].loglog([x["tc"] * 100 for x in tc], [x["v_pred"] for x in tc], "k+", ms=10)
    ax[2].set(xlabel="impratio  /  tc×100 [s]", ylabel="creep [mm/s]", title="Parameter scans (+ = prediction)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_creep.png", dpi=130)
    plt.close(fig)
    # 3 動態
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for e in ENGINES:
        rr = S["dynamic"][e]["rows"]
        ax[0].semilogy([r["F"] for r in rr], [max(r["slip_mm"], 1e-3) for r in rr], "o-", color=col[e], label=e, ms=4)
        ax[1].plot([r["F"] for r in rr], [r["excess_mm"] for r in rr], "o-", color=col[e], label=e, ms=4)
    for a in ax:
        a.axvline(S["f_min_dynamic_N"], color="r", ls="--", lw=1)
    ax[1].axhline(2.0, color="0.5", ls=":", lw=1)
    ax[1].set_ylim(-1, 25)
    ax[0].set(xlabel="grip force F [N]", ylabel="max slip during lift [mm]", title="Fast lift 0.5 s (T005 §5.3)")
    ax[1].set(xlabel="grip force F [N]", ylabel="slip − slip(10 N) [mm]", title="Excess over high-force creep")
    ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_dynamic.png", dpi=130)
    plt.close(fig)
    # 4 F003
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(DPSI))
    for i, e in enumerate(("pb", "mj:pyr", "mj:ell")):
        by = S["f003"][e]["by_dpsi"]
        ax[0].bar(x + (i - 1) * 0.27, [by[f"{d:g}"]["locked"] for d in DPSI], 0.27, color=col[e], label=f"{e} locked")
        ax[1].plot(x, [by[f"{d:g}"]["max_angle"] for d in DPSI], "o-", color=col[e], label=e)
    ax[0].set_xticks(x, [f"{d:g}" for d in DPSI])
    ax[1].set_xticks(x, [f"{d:g}" for d in DPSI])
    ax[0].set(xlabel="held-object rotation Δψ [deg]", ylabel="locked trials (of 12)", title="F003 release lock")
    ax[1].set(xlabel="held-object rotation Δψ [deg]", ylabel="max pad-contact normal angle [deg]",
              title="Contact normal vs pad face before opening")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_f003.png", dpi=130)
    plt.close(fig)
    # 5 時間序列（下滑）
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
    for j, F in enumerate((1.2, 1.3, 2.0)):
        for e in ("pb", "mj:pyr", "mj:ell", "mj:ell10", "mj:ell_ns"):
            r = sel(M, set="series", engine=e, F=F)[0]
            ax[j].plot(r["t"], r["slip_series_mm"], color=col[e], label=e)
        ax[j].set(xlabel="t [s]", ylabel="slip [mm]", title=f"F = {F} N (F/F_min = {F / fmin:.2f})")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_series.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
