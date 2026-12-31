"""T606 SSM 方向性速度上界與等待姿態：評估。

比較的條件
* ssm  ：T306a/T306b 連續 SSM（機器人速度上界不分方向）
* dir  ：沿已知路徑驗證的方向性位移（`sixaxis/ssmdir.py`，附安全性證明）
* dirn ：字面做法——把最近點速度朝向人員的分量代入 S_p(v)（只在證偽試驗與試驗台，不進班次）
* dirc ：dir ＋避開人員站位的等待姿態（`CrewConfig.wait_pose = "clear"`）
* none ：人員走入、不減速（產能上限；種子 1–3 引用 T306b）

事先判準（2026-12-30，正式評估前提交；開發時只看過證偽試驗 80 例與種子 1 的前 220 s）
S1 安全（必要）：dir／dirc 在證偽試驗（人員 v_h = 1.6 m/s、量測誤差恆為最壞的 Z_d）、試驗台（v_h ≤ 1.6 m/s）與所有班次中，
   運動中最小真值分離距離都 ≥ C = 0.208 m。任何一例低於 C 即不採用。
S2 反例：dirn 在同一批證偽試驗／試驗台中是否低於 C（預期會；列出例數與最小值）。
S3 停止模型：班次停止事件的停止時間 ≤ v/a_s + T_cyc、角點位移 ≤ v²/2a_s + 2 mm，超出者逐一說明。
P1 方向性的產能：同種子配對（種子 1–6）dir − ssm 的機器人損失時間 ∫(1 − α)dt，t 95 % 區間上界 < 0 → 損失時間有改善；
   總產出（成品＋分類）配對差的 95 % 區間下界 > 0 → 產出有改善。兩者分開判定。
P2 等待姿態：dirc − dir，同 P1。
採用規則：S1 成立且 P1 損失時間有改善 → 建議以 dir 取代 ssm；P2 的損失時間或產出有改善 → 建議採用等待姿態，否則不採用。
事先預測（由幾何，見 `--table`）：料箱 B 站位的人員離肩部外殼（軸 1）0.427 m < S₀ = 0.438 m，與姿態無關
   → 等待姿態對料箱 B 換箱沒有幫助，P2 預期不成立。

用法（班次以 numpy 2.5.3 執行，與 T306b 相同；其餘兩個版本皆可）：
  PYTHONPATH=. python3 scripts/t606_report.py --kin 2000 | --bench | --table | --pose
  PYTHONPATH=. python3 scripts/t606_report.py --cells [--seeds 1 2 3 4 5 6] [--conds ssm dir dirc none]
  PYTHONPATH=. python3 scripts/t606_report.py --replay --seeds 1 2 3   # 探索性：逐運動段重播（正式評估期間加做）
  PYTHONPATH=. python3 scripts/t606_report.py --analyse      # 由快取彙總 → docs/test-reports/data/2026-12-30_T606.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TAG = "2026-12-30_T606"
OUT = Path("docs/test-reports/data") / f"{TAG}.json"
CACHE = Path(os.environ.get("T606_CACHE", "data/t606_runs"))
T_A, T_SHIFT, RATE, V_MAX = 15.0, 1800.0, 20.0, 1.60  # 同 T306b（v_max 為其校正值）
CELLS = {"ssm": ("ssm", None), "dir": ("dir", None), "dirc": ("dir", "clear"), "none": ("none", None)}
POL_KIN = ("ssm", "tight", "dir", "dirn")
HUMANS = ("chase", "line", "still")
V_LIST, THETAS, PH_IN, PH_VIS = (0.8, 1.2, 1.6), tuple(range(0, 360, 45)), (0.0, 1.3), (0.0, 1.5, 3.0, 4.5)
SCEN = ("A_visit", "B_visit", "near", "pass")
N_REP = 20  # 逐段重播的雜訊組數
RHO = (0.164, 0.485, 0.498, 0.145, 0.177, 0.205)  # T306a 連桿群半徑 [m]


def dump(name: str, obj):
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{name}.json").write_text(json.dumps(obj, default=float))


def load(name: str):
    f = CACHE / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


# ---------------------------------------------------------------------- 1. 運動學證偽試驗
def kin_setup(seed: int):
    """隨機路徑：兩個工具朝下的隨機工作點（半徑 0.3–0.75 m、高 0.15–0.5 m、隨機方位）間的五次多項式 PTP（執行器標稱速度）；
    人員由距基座 1–3 m 的隨機方位出發。"""
    from sixaxis.commands import NOMINAL
    from sixaxis.robot import SixAxisRobot
    from sixaxis.sorting import ik_near
    from sixaxis.ssm import SSMConfig
    from sixaxis.ssmdir import KinCase
    from sixaxis.trajectory import joint_ptp, min_duration

    r = SixAxisRobot()
    rng = np.random.default_rng([seed, 606])
    q = []
    while len(q) < 2:
        th, rad, z = rng.uniform(-np.pi, np.pi), rng.uniform(0.3, 0.75), rng.uniform(0.15, 0.5)
        s = ik_near((rad * np.cos(th), rad * np.sin(th), z), rng.uniform(-np.pi, np.pi),
                    np.array([th, -1.5, -1.8, -1.4, 1.57, 0.0]))
        if s is not None:
            q.append(s)
    T = max(min_duration(q[1] - q[0], r.qd_max * NOMINAL, None, "quintic"), 0.4)
    tr = joint_ptp(q[0], q[1], T, "quintic")
    K = KinCase(r, lambda t: tuple(np.array(x) for x in zip(*[tr.state(x) for x in t], strict=True)), T, RHO,
                SSMConfig(v_max=V_MAX))
    th, rad = rng.uniform(-np.pi, np.pi), rng.uniform(1.0, 3.0)
    return K, rad * np.array([np.cos(th), np.sin(th)]), float(rng.uniform(0.0, 0.04))


def kin_case(seed: int) -> dict:
    K, h0, ph = kin_setup(seed)
    out = {"seed": seed, "T": K.T, "v": float(K.prof.v.max())}
    for p in POL_KIN:
        for h in HUMANS:
            o = K.run(p, h0, h, scan_phase=ph)
            out[f"{p}_{h}"] = [o["min_S"], o["t_end"], bool(o["done"]), o.get("v_min")]
    return out


def kin_summary(rows: list[dict], C: float) -> dict:
    from sixaxis.stats import wilson

    s = {"n": len(rows), "v_max": max(r["v"] for r in rows)}
    for p in POL_KIN:
        for h in HUMANS:
            m = np.array([r[f"{p}_{h}"][0] for r in rows])
            m = m[np.isfinite(m)]
            k = int((m < C).sum())
            s[f"{p}_{h}"] = {"n_moved": len(m), "min": float(m.min()), "q01": float(np.quantile(m, 0.01)),
                             "median": float(np.median(m)), "n_below_C": k, "n_contact": int((m <= 0).sum()),
                             "below_wilson": list(wilson(k, len(m)))}
    # 靜止人員：兩種策略都走完全程的例子，配對完成時間
    for p in ("tight", "dir", "dirn"):
        both = [(r[f"{p}_still"][1], r["ssm_still"][1], r["T"]) for r in rows
                if r["ssm_still"][2] and r[f"{p}_still"][2]]
        a = np.array(both)
        slow = a[:, 1] > a[:, 2] + 0.05  # ssm 有降速的例子
        s[f"still_time_{p}"] = {"n": len(a), "n_slowed": int(slow.sum()),
                                "T_nom": float(a[slow, 2].mean()), "T_ssm": float(a[slow, 1].mean()),
                                "T_pol": float(a[slow, 0].mean()), "n_slower": int((a[:, 0] > a[:, 1] + 1e-6).sum()),
                                "loss_ratio": float((a[slow, 0] - a[slow, 2]).sum() / (a[slow, 1] - a[slow, 2]).sum())}
    return s


# ---------------------------------------------------------------------- 2. 試驗台（T306a SSMBench）
def bench_job(j: dict) -> dict:
    from sixaxis import ssm

    nm = "bench_" + "_".join(str(v) for v in j.values()).replace(".", "p")
    r = load(nm)
    if r is not None:
        return r
    cfg = replace(ssm.SSMConfig(), v_max=0.95)
    n = 3 if j["scen"].startswith("in") else 8
    m = ssm.run_bench(j["policy"], j["scen"], j["v_h"], j["t0"], n=n, cfg=cfg)
    r = {**j, "ok": m["ok"], "T_n": m["t_done"][-1] if m["t_done"] else None, "min_S_moving": m["min_S_moving"],
         "min_S": m["min_S"], "n_contact": m["n_contact_moving"], "t_alpha0": m["t_alpha0"],
         "t_reduced": m["t_reduced"], "n_stops": m["n_stops"], "errors": m["errors"]}
    dump(nm, r)
    return r


def bench_jobs() -> list[dict]:
    J = [{"policy": p, "scen": s, "v_h": 1.2, "t0": t} for s in SCEN for t in PH_VIS for p in ("ssm", "dir", "dirn")]
    J += [{"policy": p, "scen": f"in{th}", "v_h": v, "t0": t} for p in ("dir", "dirn") for th in THETAS
          for v in V_LIST for t in PH_IN]
    return J


def bench_summary(rows, C) -> dict:
    old = json.loads(Path("data/2026-12-11_T306a.json").read_text())
    T_nom = old["visits"]["T_nom"]
    s = {"T_nom": T_nom, "rows": rows}
    ref = {(r["scen"], r["t0"]): r["T_n"] for r in old["visits"]["rows"] if r["policy"] == "ssm"}
    mine = {(r["scen"], r["t0"]): r["T_n"] for r in rows if r["policy"] == "ssm"}
    s["ssm_vs_T306a_max_dT"] = max(abs(ref[k] - mine[k]) for k in mine)
    vis = {}
    for sc in SCEN:
        for p in ("ssm", "dir", "dirn"):
            R = sorted((r for r in rows if r["scen"] == sc and r["policy"] == p), key=lambda r: r["t0"])
            L = np.array([r["T_n"] - T_nom for r in R])
            vis[f"{sc}_{p}"] = {"loss": L.tolist(), "mean": float(L.mean()), "sd": float(L.std(ddof=1)),
                                "min_S_moving": min(r["min_S_moving"] for r in R), "ok": sum(r["ok"] for r in R),
                                "t_alpha0": float(np.mean([r["t_alpha0"] for r in R]))}
        d = np.array(vis[f"{sc}_dir"]["loss"]) - np.array(vis[f"{sc}_ssm"]["loss"])
        vis[f"{sc}_dir-ssm"] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "vals": d.tolist()}
    s["visits"] = vis
    intr = {}
    for p in ("ssm", "dir", "dirn"):
        for v in V_LIST:
            R = [r for r in (old["intrude"]["rows"] if p == "ssm" else rows) if r["policy"] == p and r["v_h"] == v
                 and (p == "ssm" or r["scen"].startswith("in"))]
            m = [r["min_S_moving"] for r in R]
            intr[f"{p}_{v}"] = {"n": len(m), "min": min(m), "n_below_C": sum(x < C for x in m),
                                "n_contact": sum(r["n_contact"] > 0 for r in R)}
    s["intrude"] = intr
    return s


# ---------------------------------------------------------------------- 3. 幾何：站位 × 工作姿態
def table() -> dict:
    """人員站在各站位時，肩部外殼（L1）與其餘連桿（L2 以後）的分離距離，以及允許的速度上限。"""
    import pybullet as pb

    from sixaxis import ssm
    from sixaxis.planning import CollisionChecker
    from sixaxis.scene import pocket_centers
    from sixaxis.sorting import ik_near
    from sixaxis.ssmdir import closest, directed_limit
    from sixaxis.ssmshift import ACCESS, Q_CLEAR
    from sixaxis.taskcell import BINS, Z_CLEAR
    from sixaxis.tending import P_IN, P_OUT, Q_REF

    cfg = ssm.SSMConfig(v_max=V_MAX)
    cc = CollisionChecker([], floor=False)
    q0 = ik_near(P_OUT, 0.0, Q_REF)
    P = {"門外點": q0, "等待姿態": np.array(Q_CLEAR), "機台內": ik_near(P_IN, 0.0, q0, sym=False),
         "料盤": ik_near((*pocket_centers()[0], Z_CLEAR), 0.0, q0, sym=False),
         "輸送帶末端": ik_near((0.45, 0.45, Z_CLEAR), 0.0, q0, sym=False),
         "料箱 A": ik_near((*BINS["binA"][:2], Z_CLEAR), 0.0, q0), "料箱 B": ik_near((*BINS["binB"][:2], Z_CLEAR), 0.0, q0)}
    out = {"S0": cfg.S0, "poses": {k: [float(x) for x in q] for k, q in P.items()}, "S": {}}
    caps = {k: ssm._capsule(cc.cid, a.stand, False) for k, a in ACCESS.items()}
    for k, h in caps.items():
        row = {}
        for nm, q in P.items():
            for j in range(6):
                pb.resetJointState(cc.arm, j, float(q[j]), physicsClientId=cc.cid)
            pts = [c for c in pb.getClosestPoints(cc.arm, h, 4.0, physicsClientId=cc.cid) if c[3] >= 0]
            row[nm] = {"L1": min(c[8] for c in pts if c[3] == 0), "L2+": min(c[8] for c in pts if c[3] >= 1),
                       "link": int(min(pts, key=lambda c: c[8])[3])}
            assert abs(min(row[nm]["L1"], row[nm]["L2+"]) - closest(cc.cid, cc.arm, h)[0]) < 1e-9
        out["S"][k] = row
    Ss = (0.45, 0.5, 0.6, 0.7, 1.0, 1.5, 2.0, 2.5)
    out["vlim"] = {"S": Ss, "iso": [ssm.v_limit(s, cfg) for s in Ss],
                   **{f"dir_{c}": [directed_limit(s, cfg, c) for s in Ss] for c in (1.0, 0.0, -1.0)}}
    # 參數靈敏度：同一分離距離下的不分方向速度上限（只算公式，沒有模擬）
    var = {"目前": cfg, "停止減速度 a_s = 4 m/s²（原 2）": replace(cfg, a_s=4.0),
           "偵測能力 d = 30 mm → C = 0.128 m（原 40 mm、0.208 m）": replace(cfg, C=8 * (30 - 14) / 1000),
           "掃描＋延遲 45 ms（原 90 ms）": replace(cfg, T_scan=0.02, T_lat=0.025),
           "三者同時": replace(cfg, a_s=4.0, C=0.128, T_scan=0.02, T_lat=0.025)}
    out["sens"] = {k: {"S0": c.S0, "v": [ssm.v_limit(s, c) for s in Ss]} for k, c in var.items()}
    # 站位需離基座軸多遠，肩部外殼才允許速度 v（L1 半徑 0.06 m、膠囊下半球使 L1 高度處多出的距離忽略＝保守）
    out["stand_r"] = {str(v): ssm.protective_distance(v, cfg) + ssm.R_H + 0.06 for v in (0.0, 0.1, 0.25, 0.5)}
    out["stand_r_now"] = {k: float(np.hypot(*a.stand)) for k, a in ACCESS.items()}
    cc.close()
    return out


def pose_search(args) -> dict:
    """避開站位的等待姿態：隨機＋局部搜尋。限制：L2 以後離 5 個站位 ≥ need、離相機視野中心 ≥ 0.19 m、
    自／障礙物間隙 ≥ 門外點的 0.8 倍、到門外點的直線關節路徑保證無碰撞；目標：離門外點移動時間最短。"""
    need, seed, budget = args
    from sixaxis.planning import CollisionChecker
    from sixaxis.robot import SixAxisRobot
    from sixaxis.scenarios import workcell_boxes
    from sixaxis.shift import pallet_box
    from sixaxis.sorting import ik_near, move_time
    from sixaxis.ssm import R_H
    from sixaxis.ssmdir import Outline
    from sixaxis.ssmshift import ACCESS
    from sixaxis.taskcell import bin_boxes
    from sixaxis.tending import P_OUT, Q_REF, machine_boxes

    r = SixAxisRobot()
    cc = CollisionChecker([b for b in workcell_boxes() if b.name != "cube"] + machine_boxes("both") + bin_boxes()
                          + [pallet_box()])
    q0 = ik_near(P_OUT, 0.0, Q_REF)
    st = [a.stand for a in ACCESS.values()]
    cmin = 0.8 * cc.clearance(q0)
    rng = np.random.default_rng([seed, 606])
    best, q_b, n, s_max = np.inf, None, 0, -1.0
    t0 = time.time()
    while time.time() - t0 < budget:
        n += 1
        q = q0.copy()
        if q_b is None or n % 2 == 0:
            q[:5] = rng.uniform([-2, -2.6, -2.8, -3.1, -3.1], [2.5, -0.3, 2.8, 3.1, 3.1])
        else:
            q[:5] = q_b[:5] + rng.normal(0, 0.1, 5)
        o = Outline(r, [q], links=range(1, 7))
        s = min(float(o.distance(h)[0]) for h in st)
        if s > s_max and cc.clearance(q) >= cmin:
            s_max = s
        if s < need or np.any(np.abs(q) > np.pi) or q[1] > 0:
            continue
        c = move_time(q0, q)
        if c >= best or float(o.distance((0.41, 0.45))[0]) + R_H < 0.19 or cc.clearance(q) < cmin:
            continue
        if cc.edge_free(q0, q):
            best, q_b = c, q
    cc.close()
    return {"need": need, "seed": seed, "n": n, "s_max": s_max, "t_move": best,
            "q": None if q_b is None else [float(x) for x in q_b]}


# ---------------------------------------------------------------------- 4. 班次
def cell_job(args) -> dict:
    cond, seed = args
    nm = f"cell_{cond}_s{seed}"
    r = load(nm)
    if r is not None:
        return r
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig
    from sixaxis.ssm import SSMConfig
    from sixaxis.ssmshift import CrewConfig, run_cobot_shift

    pol, wp = CELLS[cond]
    w = time.time()
    m = run_cobot_shift(ShiftConfig(seed=seed, T_a=T_A, T_shift=T_SHIFT, contact_fix=False), FaultConfig(rate_h=RATE),
                        CrewConfig(policy=pol, ssm=SSMConfig(v_max=V_MAX), wait_pose=wp), keep_log=cond != "none")
    m.update(cond=cond, wall=time.time() - w, numpy=np.__version__)
    m.pop("series", None)
    dump(nm, m)
    return m


def record_job(seed: int) -> dict:
    """（探索性，看到部分班次結果後加做）ssm 班次重跑一次，只讀記錄人員在場時每段運動的路徑、開始時刻與實際歷時。"""
    nm = f"motions_s{seed}"
    r = load(nm)
    if r is not None:
        return r
    from sixaxis.shift import ShiftConfig
    from sixaxis.shiftfault import FaultConfig
    from sixaxis.ssm import SSMConfig
    from sixaxis.ssmshift import CobotShiftCell, CrewConfig

    c = CobotShiftCell(scfg=ShiftConfig(seed=seed, T_a=T_A, T_shift=T_SHIFT, contact_fix=False), fcfg=FaultConfig(rate_h=RATE),
                       crew=CrewConfig(policy="ssm", ssm=SSMConfig(v_max=V_MAX)))
    L, rec, cur = c.layer, [], {}
    begin, end = L.begin_motion, L.end_motion

    def b(traj, T):
        begin(traj, T)
        ts = np.linspace(0.0, T, len(L.prof.v))
        q, qd, _ = traj(ts)
        cur.update(t0=c.s.t, T=T, q=np.asarray(q).round(6).tolist(), qd=np.asarray(qd).round(6).tolist(),
                   alpha0=L.alpha, lost0=L.t_lost, job=[id(j) for _, j in L.active()])

    def e():
        end()
        if cur and (cur["job"] or L.t_lost > cur["lost0"]):
            rec.append({k: cur[k] for k in ("t0", "T", "q", "qd", "alpha0")}
                       | {"dt": c.s.t - cur["t0"], "lost": L.t_lost - cur["lost0"]})
        cur.clear()

    L.begin_motion, L.end_motion = b, e
    try:
        m = c.run()
        jobs = [{"access": j.access, "t_appear": j.t_appear, "dwell": j.t_done - j.t_arrive, "t_gone": j.t_gone, "v": j.v}
                for j in c.hjobs]
    finally:
        c.close()
    out = {"seed": seed, "motions": rec, "jobs": jobs, "fin_times": m["fin_times"], "t_lost": m["ssm"]["t_lost"]}
    dump(nm, out)
    return out


def replay_job(seed: int) -> dict:
    from sixaxis.robot import SixAxisRobot
    from sixaxis.ssm import SSMConfig
    from sixaxis.ssmdir import KinCase
    from sixaxis.ssmshift import ACCESS, PART_HALF, job_path

    d, r, cfg = load(f"motions_s{seed}"), SixAxisRobot(), SSMConfig(v_max=V_MAX)
    rho = load("rho")
    rows, reps = [], np.zeros((N_REP, 5))  # reps：各組雜訊的總損失（ssm、tight、dir、ssm 與 dir 的 S < S₀ 部分）
    for i, m in enumerate(d["motions"]):
        q, qd = np.array(m["q"]), np.array(m["qd"])
        K = KinCase(r, lambda ts, q=q, qd=qd: (q, qd, None), m["T"], rho, cfg, PART_HALF)
        hs = [(j["t_appear"], j["t_gone"], job_path(ACCESS[j["access"]], j["t_appear"], j["dwell"], j["v"]).pos) for j in d["jobs"]
              if j["t_appear"] < m["t0"] + m["dt"] + 1.0 and j["t_gone"] > m["t0"] - 0.1]
        far = np.array([20.0, 20.0])
        P = [lambda t, a=a, b=b, p=p: p(t) if a <= t < b else far for a, b, p in hs]
        o = {p: K.replay(p, P, m["t0"], np.random.default_rng([seed, i, 606]), m["alpha0"]) for p in ("ssm", "tight", "dir")}
        for k in range(N_REP):  # 兩種控制律用同一組雜訊
            x = {p: K.replay(p, P, m["t0"], np.random.default_rng([seed, i, k, 606]), m["alpha0"]) for p in o}
            reps[k] += [x["ssm"]["lost"], x["tight"]["lost"], x["dir"]["lost"], x["ssm"]["lost_S0"], x["dir"]["lost_S0"]]
        rows.append({"t0": m["t0"], "T": m["T"], "dt": m["dt"], "lost": m["lost"]}
                    | {f"{p}_{k}": o[p][k] for p in o for k in ("T", "lost", "lost_S0")})
    return {"seed": seed, "rows": rows, "t_lost_shift": d["t_lost"], "reps": reps.tolist()}


def replay_summary(R: list[dict]) -> dict:
    """逐班次：N_REP 組雜訊的平均損失時間；單段歷時差取第一組雜訊的 ssm 重播對班次實際。"""
    out = {"per_seed": [], "seeds": [r["seed"] for r in R], "n_rep": N_REP}
    for r in R:
        a = {k: np.array([x[k] for x in r["rows"]]) for k in r["rows"][0]}
        X = np.array(r["reps"])
        dT = np.abs(a["ssm_T"] - a["dt"])
        d = X[:, 2] - X[:, 0]
        s = {"seed": r["seed"], "n": len(r["rows"]), "lost_shift": r["t_lost_shift"], "lost_recorded": float(a["lost"].sum())}
        s |= dict(zip(("lost_ssm", "lost_tight", "lost_dir", "lost_S0_ssm", "lost_S0_dir"), X.mean(0).tolist(), strict=True))
        s |= {"sd_ssm": float(X[:, 0].std(ddof=1)), "diff_sd": float(d.std(ddof=1)), "diff_min": float(d.min()), "diff_max": float(d.max()),
              "dT_median": float(np.median(dT)), "dT_q90": float(np.quantile(dT, 0.9)), "dT_max": float(dT.max())}
        out["per_seed"].append(s)
    return out


def per_cell(r: dict) -> dict:
    s = r["ssm"]
    ev = [e for e in s["events"] if not e.get("resumed")]
    Tc = 0.01
    out = {k: r[k] for k in ("seed", "cond", "finished", "sorted", "output", "availability", "presence", "t_await",
                             "n_entries", "fin_times", "wall", "numpy")}
    out.update({k: s[k] for k in ("t_lost", "t_lost_S0", "t_lost_L1", "t_alpha0", "t_reduced", "t_motion",
                                  "min_S_moving", "min_S", "n_contact_moving", "n_clear", "v_obs", "n_stops")})
    out["n_ev"] = len(ev)
    out["over_T"] = [{k: e[k] for k in ("t_trig", "v0", "vW0", "T_stop", "pred_T", "disp")} for e in ev
                     if e["T_stop"] > e["pred_T"] + Tc + 1e-9]
    out["over_S"] = [{k: e[k] for k in ("t_trig", "v0", "vW0", "T_stop", "pred_S", "disp")} for e in ev
                     if e["disp"] > e["pred_S"] + 0.002]
    out["max_T_ratio"] = max((e["T_stop"] / (e["pred_T"] + Tc) for e in ev), default=None)
    out["final_bad"], out["audit_bad"] = len(r["final_audit"]["abnormal"]), len(r["audit_bad"])
    out["calls"] = [o["why"] for o in r["operator"]]
    by = {}
    for j in r["jobs"]:
        b = by.setdefault(j["kind"], {"n": 0, "t_lost": 0.0, "t_lost_S0": 0.0, "t_lost_L1": 0.0, "min_S_moving": [],
                                      "min_S": []})
        b["n"] += 1
        for k in ("t_lost", "t_lost_S0", "t_lost_L1"):
            b[k] += j[k]
        for k in ("min_S_moving", "min_S"):
            if math.isfinite(j[k]):
                b[k].append(j[k])
    out["by_kind"] = by
    return out


def t_ci(d) -> dict:
    from scipy.stats import t as tdist

    d = np.asarray(d, float)
    n = len(d)
    m, sd = float(d.mean()), float(d.std(ddof=1)) if n > 1 else float("nan")
    h = float(tdist.ppf(0.975, n - 1)) * sd / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": m, "sd": sd, "lo": m - h, "hi": m + h, "vals": d.tolist()}


def cells_summary() -> dict:
    old = json.loads(Path("data/2026-12-11_T306b.json").read_text())["summary"]
    R = {}
    for c in CELLS:
        for s in range(1, 13):
            r = load(f"cell_{c}_s{s}")
            if r is not None:
                R[(c, s)] = per_cell(r)
    out = {"runs": list(R.values()), "repro": {}}
    for c in ("ssm", "none"):  # 與 T306b 的重現
        for o in old[c]["per_seed"]:
            r = R.get((c, o["seed"]))
            if r is None:
                if c == "none":
                    R[(c, o["seed"])] = {k: o.get(k) for k in ("seed", "cond", "finished", "sorted", "output",
                                                               "t_lost", "min_S_moving", "n_contact_moving",
                                                               "presence")} | {"from_T306b": True}
            else:
                out["repro"][f"{c}_s{o['seed']}"] = {
                    "same_fin_times": r["fin_times"] == o["fin_times"], "same_sorted": r["sorted"] == o["sorted"],
                    "d_t_lost": r["t_lost"] - o["t_lost"], "d_min_S": r["min_S_moving"] - o["min_S_moving"]}
    out["agg"], out["pairs"] = {}, {}
    for c in CELLS:
        X = [R[(c, s)] for s in range(1, 13) if (c, s) in R]
        if X:
            out["agg"][c] = {k: t_ci([x[k] for x in X]) for k in ("finished", "sorted", "output", "t_lost", "presence")
                             if all(x.get(k) is not None for x in X)}
            out["agg"][c]["min_S_moving"] = [x["min_S_moving"] for x in X]
            out["agg"][c]["n_contact_moving"] = [x["n_contact_moving"] for x in X]
    for a, b in (("dir", "ssm"), ("dirc", "dir"), ("dirc", "ssm"), ("ssm", "none"), ("dir", "none"), ("dirc", "none")):
        S = [s for s in range(1, 13) if (a, s) in R and (b, s) in R]
        if len(S) >= 2:
            out["pairs"][f"{a}-{b}"] = {"seeds": S} | {k: t_ci([R[(a, s)][k] - R[(b, s)][k] for s in S])
                                                      for k in ("finished", "sorted", "output", "t_lost")}
            if b != "none":
                per = [R[(a, s)]["t_lost"] / sum(R[(a, s)]["n_entries"].values())
                       - R[(b, s)]["t_lost"] / sum(R[(b, s)]["n_entries"].values()) for s in S]
                out["pairs"][f"{a}-{b}"]["t_lost_per_entry"] = t_ci(per)
    return out


def analyse() -> dict:
    from sixaxis.ssm import SSMConfig

    C = SSMConfig().C
    res = {"tag": TAG, "C": C, "S0": SSMConfig().S0, "numpy_analyse": np.__version__}
    kin = load("kin")
    if kin:
        res["kin"] = {"summary": kin_summary(kin["rows"], C), "numpy": kin["numpy"], "wall": kin["wall"],
                      "worst": {p: sorted(([r["seed"], h, r[f"{p}_{h}"][0]] for r in kin["rows"] for h in HUMANS
                                           if np.isfinite(r[f"{p}_{h}"][0])), key=lambda x: x[2])[:5]
                                for p in POL_KIN}}
    b = load("bench")
    if b:
        res["bench"] = bench_summary(b["rows"], C) | {"numpy": b["numpy"], "wall": b["wall"]}
    for k in ("table", "pose"):
        x = load(k)
        if x:
            res[k] = x
    if load("replay"):
        res["replay"] = replay_summary(load("replay"))
    if any(CACHE.glob("cell_*.json")):
        res["cells"] = cells_summary()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kin", type=int, metavar="N")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--pose", action="store_true")
    ap.add_argument("--cells", action="store_true")
    ap.add_argument("--replay", action="store_true", help="探索性：記錄 ssm 班次的運動段並以各控制律重播")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--conds", nargs="+", default=list(CELLS))
    a = ap.parse_args()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    w = time.time()
    if a.kin:
        with Pool(a.procs) as p:
            rows = p.map(kin_case, range(a.kin), chunksize=4)
        dump("kin", {"rows": rows, "numpy": np.__version__, "wall": time.time() - w})
    if a.bench:
        with Pool(a.procs) as p:
            rows = p.map(bench_job, bench_jobs(), chunksize=1)
        dump("bench", {"rows": rows, "numpy": np.__version__, "wall": time.time() - w})
    if a.table:
        dump("table", table())
    if a.pose:
        with Pool(a.procs) as p:
            dump("pose", p.map(pose_search, [(0.44, s, 50.0) for s in range(1, 5)]))
    if a.cells:
        # 種子優先：每個種子的各條件先跑完，中斷時仍有完整的配對；none 種子 1–3 引用 T306b
        J = [(c, s) for s in a.seeds for c in a.conds if not (c == "none" and s <= 3)]
        with Pool(a.procs) as p:
            for r in p.imap_unordered(cell_job, J, chunksize=1):
                x = r["ssm"]
                print(r["cond"], r["seed"], r["finished"], r["sorted"], "lost", round(x["t_lost"], 1), "minS",
                      round(x["min_S_moving"], 3), "wall", round(r["wall"]), flush=True)
    if a.replay:
        from sixaxis.graspsim import GraspScene
        from sixaxis.ssm import link_geometry
        from sixaxis.ssmshift import PART_HALF

        with tempfile.TemporaryDirectory() as td:  # 連桿群半徑（同班次安全層：門外點姿態、持握件包絡）
            from sixaxis.sorting import ik_near
            from sixaxis.tending import P_OUT, Q_REF

            s = GraspScene(workcell=True, urdf_path=Path(td) / "a.urdf")
            s.sim.set_state(ik_near(P_OUT, 0.0, Q_REF))
            dump("rho", [float(np.max(np.linalg.norm(g, axis=1))) for g in link_geometry(s.sim, s.r, part_half=PART_HALF)])
            s.close()
        with Pool(a.procs) as p:
            S = [x for x in a.seeds]
            p.map(record_job, S, chunksize=1)
            dump("replay", p.map(replay_job, S, chunksize=1))
    if a.analyse:
        r = analyse()
        print(json.dumps({k: r[k] for k in r if k in ("kin", "S0", "C")}, indent=1, default=float)[:4000])
        if "cells" in r:
            print(json.dumps(r["cells"]["pairs"], indent=1)[:4000])
    print("wall", round(time.time() - w, 1))


if __name__ == "__main__":
    main()
