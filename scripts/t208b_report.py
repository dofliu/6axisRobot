"""T208b：失敗偵測器的誤報率／漏報率——T204 取放（腳本 FSM 與 RL SAC＋示範 s1）× 6 種條件（標稱＋5 種故障）。

1. 校正（種子 0–99，標稱，兩種策略）：碰撞門檻 th_i = 1.5·max|r_i − τ_pay,i| + 0.3 N·m
   （只取無真值接觸的回合），有害飽和的追蹤誤差門檻 e_sat = 2·max ‖q_ref − q‖∞（無任何真值事件的回合）。
2. 測試（種子 1000–1199，與 T207 相同情境）：2 策略 × 6 條件 × 200 = 2400 回合（4 行程）。
3. 觀測器階躍測試：靜止姿態下在法蘭施加已知外力，比較 r(t) 與 Jᵀ F (1 − e^{−K_O t}) 及偵測延遲理論。

PYTHONPATH=. python3 scripts/t208b_report.py          # 校正＋測試＋觀測器測試，寫 JSON
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pybullet as pb

from sixaxis import compare as C
from sixaxis import detect as D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
TAG = "2026-12-04_T208b"
POLICIES = ["scripted", "sac_place_demo_s1"]  # T204 最佳模型（models/T204_best.txt）
CALIB = range(0, 100)
TEST = range(1000, 1200)
CHUNK = 50


def _job(args):
    import torch

    torch.set_num_threads(1)  # 4 行程 × 多執行緒 torch 會超額訂閱 4 核
    name, fault, seeds, th, e_sat = args
    env, pol = C.make("place", name)
    cfg = D.DetectorConfig(th=None if th is None else np.asarray(th))
    mon = D.FailureMonitor(env, cfg)
    gt = D.GroundTruth(env, cfg, e_sat=e_sat)
    f = D.Fault(env, fault)
    out = []
    for s in seeds:
        r = D.run_detect_episode(env, pol, s, f, mon, gt)
        r["policy"] = name
        out.append(r)
    f.close()
    env.close()
    return out


def run_pool(jobs):
    with Pool(4) as p:
        res = p.map(_job, jobs, chunksize=1)
    return [r for rr in res for r in rr]


def calibrate():
    jobs = [(n, "none", list(CALIB[i:i + CHUNK]), None, 0.05) for n in POLICIES for i in range(0, len(CALIB), CHUNK)]
    res = run_pool(jobs)
    clean = [r for r in res if not r["gt"]["collision"] and r["obj_contact"] is None]
    max_rc = np.max([r["max_rc"] for r in clean], axis=0)
    th = D.calibrate_thresholds(max_rc)
    e_sat = 2.0 * max(r["max_track"] for r in res if not any(r["gt"].values()))
    return {"n": len(res), "n_clean": len(clean), "max_rc": max_rc.tolist(), "th": th.tolist(), "e_sat": e_sat,
            "n_gt_collision": sum(r["gt"]["collision"] for r in res),
            "gt_collision_by_policy": {n: sum(r["gt"]["collision"] for r in res if r["policy"] == n)
                                       for n in POLICIES},
            "max_track": {n: max(r["max_track"] for r in res if r["policy"] == n) for n in POLICIES},
            "episodes": [{k: r[k] for k in ("policy", "seed", "gt", "alarm", "max_rc", "max_track", "success")}
                         for r in res]}


def observer_step_test(forces=(5.0, 10.0, 20.0, 40.0), K_O=25.0):
    """靜止姿態（home）以計算力矩內環保持，在法蘭 TCP 施加水平力 F（世界 x 向）1 s；
    比較 r 與 Jᵀ[F; r_TCP × F]，以及關節 2 越過 th 的延遲 vs −ln(1 − th/τ_ext)/K_O。"""
    from sixaxis.pbsim import FLANGE

    env, _ = C.make("place", "scripted")
    cfg = D.DetectorConfig(K_O=K_O, th=np.full(6, 1e9))
    mon = D.FailureMonitor(env, cfg, sensors=D.SensorModel(0.0, 0.0, 0.0), camera=False)
    out = []
    for F in forces:
        env.reset(seed=0, options={"q0": env.q_home, "obj_xy": [0.6, -0.2], "goal_xy": [0.4, 0.15]})
        mon.reset(0)
        mon.record = True
        rec = {"on": False, "tau": []}
        Fv = np.array([F, 0.0, 0.0])

        def push(e, Fv=Fv):
            q, _ = e.pbr.get_state()
            if rec["on"]:
                p, _, _ = e.tcp()
                pb.applyExternalForce(e.body, FLANGE, Fv.tolist(), p.tolist(), pb.WORLD_FRAME,
                                      physicsClientId=e.cid)
                J = e.robot.jacobian(q)
                rec["tau"].append(J.T @ np.concatenate([Fv, np.cross(p - e.robot.fk(q)[:3, 3], Fv)]))
            else:
                rec["tau"].append(np.zeros(6))

        env.substep_cb = push
        for _ in range(10):  # 靜止 0.5 s
            env.step(np.zeros(4))
        t_on = mon.t
        rec["on"] = True
        rec["tau"].pop()
        push(env)  # 第一個子步的力（之後由 callback 在每個子步後施加給下一子步）
        for _ in range(20):
            env.step(np.zeros(4))
        env.substep_cb = None
        tr = np.array(mon.trace)
        n = min(len(tr), len(rec["tau"]))
        tr, tau = tr[:n], np.array(rec["tau"][:n])
        t = tr[:, 0] - t_on
        r = tr[:, 1:7]
        # 預測：τ_ext(t)（沿實際軌跡、施力後的姿態）經一階低通 ṙ = K_O(τ_ext − r)（與觀測器同一離散化）
        pred = np.zeros_like(tau)
        for i in range(1, n):
            pred[i] = pred[i - 1] + K_O * env.dt * (tau[i - 1] - pred[i - 1])
        j = int(np.argmax(np.abs(tau[t > 0][0])))
        tau0 = tau[t > 0][0][j]
        th = 0.5 * abs(tau0)
        k = int(np.argmax((t > 0) & (np.abs(r[:, j]) > th)))
        on = t > 0
        out.append({"F": F, "tau_ext0": tau[on][0].tolist(), "tau_ext_end": tau[-1].tolist(),
                    "r_end": r[-1].tolist(), "joint": j, "th": th,
                    "err_max": float(np.max(np.abs(r[on] - pred[on]))), "peak": float(np.max(np.abs(tau[on]))),
                    "t_cross": float(t[k]), "t_theory": D.observer_delay(th, tau0, K_O),
                    "t": t[::5].tolist(), "r_j": r[::5, j].tolist(), "pred_j": pred[::5, j].tolist(),
                    "tau_j": tau[::5, j].tolist()})
    mon.detach()
    env.close()
    return out


def main():
    t0 = time.time()
    cal = calibrate()
    print("calib", cal["th"], cal["e_sat"], cal["n_clean"], f"{time.time() - t0:.0f}s", flush=True)
    jobs = [(n, f, list(TEST[i:i + CHUNK]), cal["th"], cal["e_sat"])
            for n in POLICIES for f in D.FAULTS for i in range(0, len(TEST), CHUNK)]
    t1 = time.time()
    res = run_pool(jobs)
    t_test = time.time() - t1
    print("test", len(res), f"{t_test:.0f}s", flush=True)
    obs = observer_step_test()
    DATA.mkdir(parents=True, exist_ok=True)
    out = {"calib": cal, "results": res, "observer_step": obs, "wall_s": {"total": time.time() - t0, "test": t_test},
           "config": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                      for k, v in vars(D.DetectorConfig()).items()},
           "sensors": vars(D.SensorModel())}
    (DATA / f"{TAG}.json").write_text(json.dumps(out, default=float))
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
