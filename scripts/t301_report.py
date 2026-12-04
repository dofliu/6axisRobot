"""T301：故障注入測試平台的特性量測——T204 取放（腳本 FSM 與 RL SAC＋示範 s1）× 9 個命名故障情境 × 種子 1000–1199。

1. 主矩陣：`faults.catalogue()` 9 情境 × 2 策略 × 200 = 3600 回合（4 行程）：成功率、觸發率、觸發時刻、失敗型態。
2. 重現性：腳本 FSM × 9 情境 × 種子 1000–1019 再跑一次，比對逐步物件軌跡與故障統計是否逐位元相同；
   並比對情境（物件起點/目標）與無故障時相同。
3. 夾持滑脫 Coulomb 邊界：F_low ∈ 0.3–5 N × 腳本 × 40 種子，對照 F_min = m(g + a_z)/(2μ)。
4. 控制延遲斜坡落後：T_d ∈ {0, 20, 40, 60} ms，固定 TCP 速度指令下穩態 q_ref − q vs q̇_d T_d。
5. 力矩降額靜力裕度：沿腳本標稱軌跡的 max |g(q)|/τ_max（模型），與降額 30 % 的 0.7 比較。

PYTHONPATH=. python3 scripts/t301_report.py
"""

from __future__ import annotations

import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sixaxis import compare as C
from sixaxis import faults as F
from sixaxis.rlplace import run_place_episode

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
TAG = "2026-12-05_T301"
POLICIES = ["scripted", "sac_place_demo_s1"]  # T204 最佳模型（models/T204_best.txt）
SCEN = list(F.catalogue())
TEST = range(1000, 1200)
CHUNK = 50
SLIP_F = [0.3, 0.5, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 2.0, 3.0, 5.0]
SLIP_SEEDS = range(1000, 1040)


def _episode(env, pol, scen_specs, seed, record=False):
    inj = F.FaultInjector(env, scen_specs)
    try:
        r = run_place_episode(env, inj.wrap_policy(pol), seed, record=record)
        st = inj.stats()
    finally:
        inj.close()
    return r, st


def _job(args):
    import torch

    torch.set_num_threads(1)
    name, scen, seeds = args
    env, pol = C.make("place", name)
    specs = F.catalogue()[scen]
    out = []
    for s in seeds:
        r, st = _episode(env, pol, specs, s)
        out.append({"policy": name, "scen": scen, "seed": s, "success": r["success"], "drop": r["drop"],
                    "collision": r["collision"], "tipped": r["tipped"], "t_success": r["t_success"],
                    "t_grasp": r["t_grasp"], "t_lift": r["t_lift"], "e_xy_final": r["e_xy_final"],
                    "tau_ratio": r["tau_ratio"], "faults": st})
    env.close()
    return out


def _repro_job(scen):
    env, pol = C.make("place", "scripted")
    specs = F.catalogue()[scen]
    out = []
    for s in range(1000, 1020):
        a, sa = _episode(env, pol, specs, s, record=True)
        b, sb = _episode(env, pol, specs, s, record=True)
        n, _ = _episode(env, pol, [], s)
        same = bool(np.array_equal(a["log"]["obj"], b["log"]["obj"]) and np.array_equal(a["log"]["q"], b["log"]["q"])
                    and sa == sb)
        scen_same = bool(a["obj_xy"] == n["obj_xy"] and a["goal_xy"] == n["goal_xy"])
        out.append({"scen": scen, "seed": s, "same": same, "scenario_same": scen_same})
    env.close()
    return out


def _slip_job(f_low):
    env, pol = C.make("place", "scripted")
    out = []
    for s in SLIP_SEEDS:
        r, st = _episode(env, pol, [F.FaultSpec("slip", level=f_low)], s, record=True)
        # 觸發後到放下前的最大向上加速度（由物件高度二次差分估計，用於 F_min(a_z)）
        z = r["log"]["obj"][:, 2]
        az = np.diff(z, 2) / env.dt_c**2
        out.append({"f_low": f_low, "seed": s, "success": r["success"], "fired": st[0]["fired"],
                    "drop_from_hand": bool(r["drop"] or not r["success"]), "az_max": float(np.max(az, initial=0.0))})
    env.close()
    return out


def delay_lag():
    env, _ = C.make("place", "scripted")
    rows = []
    for d in (0.0, 0.02, 0.04, 0.06):
        inj = F.FaultInjector(env, [F.FaultSpec("delay", level=d)] if d > 0 else [])
        try:
            env.reset(seed=1050)
            for _ in range(15):
                env.step(np.array([0.0, 0.4, 0.0, -1.0]))
            q_prev = env.q_ref.copy()
            env.step(np.array([0.0, 0.4, 0.0, -1.0]))
            u = (env.q_ref - q_prev) / env.dt_c
            q, _ = env.pbr.get_state()
            e = env.q_ref - q
        finally:
            inj.close()
        i = int(np.argmax(np.abs(u)))
        rows.append({"delay": d, "joint": i, "qd": float(u[i]), "lag": float(e[i]), "theory": F.ramp_lag(u[i], d),
                     "lag_all": e.tolist(), "qd_all": u.tolist()})
    env.close()
    return rows


def derate_margin_path():
    env, pol = C.make("place", "scripted")
    r = run_place_episode(env, pol, 1000, record=True)
    g_ratio = np.array([np.abs(env.robot.gravity_torque(q)) / env.robot.tau_max for q in r["log"]["q"]])
    tau_ratio = np.abs(r["log"]["tau"]) / env.robot.tau_max
    out = {"g_ratio_max": g_ratio.max(axis=0).tolist(), "tau_ratio_max": tau_ratio.max(axis=0).tolist(),
           "margin_min": float(np.min(F.derate_margin(env.robot, r["log"]["q"][0], 0.3)))}
    env.close()
    return out


def main():
    t0 = time.time()
    jobs = [(n, sc, list(TEST[i:i + CHUNK])) for sc in SCEN for n in POLICIES for i in range(0, len(TEST), CHUNK)]
    with Pool(4) as p:
        res = [r for rr in p.map(_job, jobs, chunksize=1) for r in rr]
        t_main = time.time() - t0
        repro = [r for rr in p.map(_repro_job, SCEN, chunksize=1) for r in rr]
        slip = [r for rr in p.map(_slip_job, SLIP_F, chunksize=1) for r in rr]
    lag = delay_lag()
    der = derate_margin_path()
    out = {"tag": TAG, "policies": POLICIES, "scenarios": SCEN, "seeds": [TEST[0], TEST[-1]],
           "catalogue": {k: [vars(s) for s in v] for k, v in F.catalogue().items()},
           "episodes": res, "repro": repro, "slip_sweep": slip, "delay_lag": lag, "derate": der,
           "f_min": F.slip_force_min(0.2, 0.8), "wall_main_s": t_main, "wall_total_s": time.time() - t0}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"{TAG}.json").write_text(json.dumps(out, ensure_ascii=False, default=float))
    print(f"done {len(res)} episodes in {t_main:.0f}s; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
