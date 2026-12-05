"""T208c：恢復策略評估——T204 取放 × T301 故障注入 × 4 方法 × 種子 1000–1199。

方法：scripted（T204 腳本 FSM，無恢復）、scripted_rec（`RecoveryPlacePolicy` 偵測＋重抓/重新規劃/等待/升級）、
rl（T204 最佳 SAC＋示範 s1，無監督）、rl_fb（`FallbackPolicy`：RL＋監督器，警報/逾時改用腳本恢復 FSM）。
情境：`recovery.scenarios()` 10 個（none、move、slip 暫態/永久、no_close、no_open、drop 暫態/永久、bump、obstacle）。
回合長度 320 步（16 s，所有方法相同）。

另做兩組掃描（scripted_rec × 種子 1000–1019）：
* no_close 故障持續 D ∈ 0.25–3.5 s：恢復率/升級率 vs D，逐次閉合「失敗與否」對照 `close_fails` 預測；
* 障礙物高 h ∈ 0.03–0.16 m：重新規劃次數 vs `raises_needed`。
以及指閉合時間 t_cl（全開 → 判定開口 58 mm）的量測。

PYTHONPATH=. python3 scripts/t208c_report.py        # ≈ 23 分鐘（4 行程）
PYTHONPATH=. python3 scripts/t208c_report.py --rerun rl_fb   # 只重跑一個方法併入 JSON（≈ 6 分鐘）
"""

from __future__ import annotations

import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sixaxis import compare as C
from sixaxis import faults as F
from sixaxis import recovery as R

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
TAG = "2026-12-05_T208c"
RL = "sac_place_demo_s1"  # T204 最佳模型（models/T204_best.txt）
METHODS = ["scripted", "scripted_rec", "rl", "rl_fb"]
SCEN = list(R.scenarios())
TEST = range(1000, 1200)
CHUNK = 50
D_SWEEP = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
H_SWEEP = [0.03, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16]
SWEEP_SEEDS = range(1000, 1020)


def make(method):
    import torch

    torch.set_num_threads(1)
    if method.startswith("rl"):
        env, rl = C.make("place", RL, max_steps=R.MAX_STEPS)
        return env, (lambda: rl) if method == "rl" else (lambda: R.FallbackPolicy(env, rl))
    env, base = C.make("place", "scripted", max_steps=R.MAX_STEPS)
    return env, (lambda: base) if method == "scripted" else (lambda: R.RecoveryPlacePolicy(env))


def slim(r, method, scen):
    r = {k: v for k, v in r.items() if k not in ("log", "frames")}
    r.update(method=method, scen=scen)
    return r


def _job(args):
    method, scen, seeds = args
    env, mk = make(method)
    specs = R.scenarios()[scen]
    out = [slim(R.run_recovery_episode(env, mk(), s, specs), method, scen) for s in seeds]
    env.close()
    return out


def _dsweep(D):
    env, mk = make("scripted_rec")
    spec = [F.FaultSpec("gripper", mode="no_close", duration=D)]
    out = [slim(R.run_recovery_episode(env, mk(), s, spec), "scripted_rec", f"D={D}") | {"D": D}
           for s in SWEEP_SEEDS]
    env.close()
    return out


def _hsweep(h):
    env, mk = make("scripted_rec")
    spec = [F.FaultSpec("obstacle", level=h)]
    out = [slim(R.run_recovery_episode(env, mk(), s, spec), "scripted_rec", f"h={h}") | {"h": h}
           for s in SWEEP_SEEDS]
    env.close()
    return out


def closing_time():
    """指由全開閉合到開口 < w_obj + δ_o（58 mm）的時間（無物件；手臂在 home 上方靜止、閉合指令）。
    以 substep_cb 逐 2 ms 子步記錄開口。"""
    env, _ = C.make("place", "scripted")
    cfg = R.RecoveryConfig()
    env.reset(seed=1000)
    for _ in range(3):
        env.step(np.array([0, 0, 0, -1.0]))
    ws = []
    env.substep_cb = lambda en: ws.append(R.W_OPEN - 2 * float(np.mean(en.g.finger_pos())))
    for _ in range(10):
        env.step(np.array([0, 0, 0, 1.0]))
    env.substep_cb = None
    env.close()
    ws = np.array(ws)
    k = int(np.argmax(ws < cfg.w_obj + cfg.delta_o))
    return {"t_cl": (k + 1) * env.dt, "w_final": float(ws[-1]), "w": ws[::5].tolist()}


def rerun(method):
    """只重跑一個方法（修正後），併入既有 JSON（其餘方法結果不變）。"""
    t0 = time.time()
    path = DATA / f"{TAG}.json"
    M = json.loads(path.read_text())
    jobs = [(method, sc, list(TEST[i:i + CHUNK])) for sc in SCEN for i in range(0, len(TEST), CHUNK)]
    with Pool(4) as p:
        new = [r for rr in p.map(_job, jobs, chunksize=1) for r in rr]
    M["episodes"] = [r for r in M["episodes"] if r["method"] != method] + new
    M.setdefault("reruns", []).append({"method": method, "wall_s": time.time() - t0})
    path.write_text(json.dumps(M, ensure_ascii=False, default=float))
    print(f"rerun {method}: {len(new)} episodes in {time.time() - t0:.0f}s")


def main():
    import sys

    if "--rerun" in sys.argv:
        return rerun(sys.argv[sys.argv.index("--rerun") + 1])
    t0 = time.time()
    jobs = [(m, sc, list(TEST[i:i + CHUNK])) for sc in SCEN for m in METHODS for i in range(0, len(TEST), CHUNK)]
    with Pool(4) as p:
        res = [r for rr in p.map(_job, jobs, chunksize=1) for r in rr]
        t_main = time.time() - t0
        dsw = [r for rr in p.map(_dsweep, D_SWEEP, chunksize=1) for r in rr]
        hsw = [r for rr in p.map(_hsweep, H_SWEEP, chunksize=1) for r in rr]
    tcl = closing_time()
    cfg = R.RecoveryConfig()
    out = {"tag": TAG, "rl": RL, "methods": METHODS, "scenarios": SCEN, "seeds": [TEST[0], TEST[-1]],
           "max_steps": R.MAX_STEPS, "cfg": vars(cfg),
           "scen_specs": {k: [vars(s) for s in v] for k, v in R.scenarios().items()},
           "episodes": res, "d_sweep": dsw, "h_sweep": hsw, "closing": tcl,
           "f_min": F.slip_force_min(0.2, 0.8), "wall_main_s": t_main, "wall_total_s": time.time() - t0}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"{TAG}.json").write_text(json.dumps(out, ensure_ascii=False, default=float))
    print(f"done {len(res)} episodes in {t_main:.0f}s; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
