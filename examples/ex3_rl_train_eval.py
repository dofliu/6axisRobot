"""範例 3：訓練與評估強化學習策略，並與傳統腳本基準比較（T201–T204、T207）。

流程：
  1. （可選，--train-seconds S）以 `sixaxis.rltrain.train` 在 reach 任務訓練一個 SAC 小模型（wall-time 預算 S 秒，
     存到 --out-dir，預設暫存目錄；不覆寫 models/），印出學習曲線，再於測試種子上評估
  2. 讀 repo 內已訓練的取放模型（`models/T204_best.txt` 指定）與腳本有限狀態機基準，在同一組測試種子
     （1000 起，與訓練/選模種子不重疊）逐回合評估：成功率＋Wilson 95 % 區間、放置誤差、首次成功時間、
     最大力矩使用率、配對差異（McNemar 精確檢定）
  3. （可選，--check-report）逐回合比對 T204 報告的資料 JSON（docs/test-reports/data/2026-11-26_T204_metrics.json）

用法（在 repo 根目錄）：
  PYTHONPATH=. python3 examples/ex3_rl_train_eval.py                       # 50 個測試種子（約 1 分鐘）
  PYTHONPATH=. python3 examples/ex3_rl_train_eval.py --n 200 --check-report  # 重現 T204 報告的 200 回合
  PYTHONPATH=. python3 examples/ex3_rl_train_eval.py --train-seconds 120 --n 20
  PYTHONPATH=. python3 examples/ex3_rl_train_eval.py --json out.json --video out.mp4

RL 回合對 numpy 版本敏感：T204 報告用 requirements.txt 的 numpy 2.4.6（容器預裝 2.5.3 下少數回合成敗會翻轉，見 CLAUDE.md）。
說明見 docs/MANUAL.md 第 7 章。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from sixaxis.rlenv import PlannerPolicy, ReachEnv, run_episode
from sixaxis.rlplace import PlaceEnv, ScriptedPlacePolicy, run_place_episode
from sixaxis.rltrain import MODELS, SB3Policy, load, train
from sixaxis.stats import wilson

ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = ROOT / "docs/test-reports/data/2026-11-26_T204_metrics.json"
TEST_SEED0 = 1000  # T201 起的測試集（1000–1199）；學習曲線評估集為 5000–5049


def best_place_model() -> str:
    return (MODELS / "T204_best.txt").read_text().split()[0]


def summarize(rows: list[dict], key_err: str = "e_xy_final") -> dict:
    n, k = len(rows), sum(r["success"] for r in rows)
    lo, hi = wilson(k, n)
    succ = [r for r in rows if r["success"]]
    ts = [r["t_success"] for r in succ if r.get("t_success") is not None]
    return {"n": n, "success": k, "success_rate": k / n, "wilson95": [lo, hi],
            "collision_rate": float(np.mean([r["collision"] for r in rows])),
            "err_succ_mean_mm": 1e3 * float(np.mean([r[key_err] for r in succ])) if succ else None,
            "t_success_mean_s": float(np.mean(ts)) if ts else None,
            "tau_ratio_max": float(np.max([r["tau_ratio"] for r in rows]))}


def paired(a: list[dict], b: list[dict]) -> dict:
    """同種子配對：b01＝只有 a 成功、b10＝只有 b 成功；McNemar 精確（二項）檢定。"""
    sa, sb = np.array([r["success"] for r in a]), np.array([r["success"] for r in b])
    a_only, b_only = int(np.sum(sa & ~sb)), int(np.sum(~sa & sb))
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return {"both": int(np.sum(sa & sb)), "a_only": a_only, "b_only": b_only, "neither": int(np.sum(~sa & ~sb)),
            "mcnemar_p": float(p)}


def fmt(name: str, s: dict, err_name: str = "放置誤差") -> str:
    e = f"{s['err_succ_mean_mm']:.2f} mm" if s["err_succ_mean_mm"] is not None else "—"
    t = f"{s['t_success_mean_s']:.2f} s" if s["t_success_mean_s"] is not None else "—"
    return (f"    {name:<26s} 成功 {s['success']:>3d}/{s['n']:<3d} = {100 * s['success_rate']:5.1f} %"
            f"（Wilson 95 % [{100 * s['wilson95'][0]:.1f}, {100 * s['wilson95'][1]:.1f}]）"
            f"  成功者{err_name} {e}  首次成功 {t}  碰撞 {100 * s['collision_rate']:.1f} %  力矩使用率 ≤ {s['tau_ratio_max']:.2f}")


def eval_place(model_name: str, seeds, frames_seed: int | None = None) -> dict:
    env = PlaceEnv(render_mode="rgb_array" if frames_seed is not None else None)
    try:
        rl = SB3Policy(load(MODELS / f"{model_name}_best.zip"))
        fsm = ScriptedPlacePolicy(env)
        w0 = time.perf_counter()
        res_rl = [run_place_episode(env, rl, s) for s in seeds]
        w1 = time.perf_counter()
        res_fsm = [run_place_episode(env, fsm, s) for s in seeds]
        w2 = time.perf_counter()
        frames = None
        if frames_seed is not None:
            frames = {nm: run_place_episode(env, pol, frames_seed, frames=True)["frames"]
                      for nm, pol in (("rl", rl), ("scripted", fsm))}
    finally:
        env.close()
    return {"rl": res_rl, "scripted": res_fsm, "wall_s": {"rl": w1 - w0, "scripted": w2 - w1}, "frames": frames}


def eval_reach(model_path: Path, seeds) -> dict:
    env = ReachEnv(action_mode="ee")
    try:
        pol = SB3Policy(load(model_path, algo="sac"))
        res = [run_episode(env, pol, s) for s in seeds]
    finally:
        env.close()
    envj = ReachEnv(action_mode="joint")
    try:
        base = [run_episode(envj, PlannerPolicy(envj), s) for s in seeds]
    finally:
        envj.close()
    return {"rl": res, "planner": base}


def check_report(model_name: str, res: dict) -> dict:
    """逐回合比對 T204 報告資料：成功旗標與最終放置誤差。"""
    rep = json.loads(REPORT_JSON.read_text(encoding="utf-8"))["per_episode"]
    out = {}
    for key, name in (("rl", model_name), ("scripted", "scripted")):
        ref = {r["seed"]: r for r in rep.get(name, [])}
        rows = [(r, ref.get(r["seed"])) for r in res[key]]
        rows = [(r, q) for r, q in rows if q is not None]
        same = sum(r["success"] == q["success"] for r, q in rows)
        de = max((abs(r["e_xy_final"] - q["e_xy_final"]) for r, q in rows), default=float("nan"))
        out[key] = {"compared": len(rows), "same_success": same, "max_abs_diff_e_xy_mm": 1e3 * de}
    return out


def demo_train(seconds: float, out_dir: Path, seeds) -> dict:
    """reach 任務 SAC 小規模訓練（只為示範 API；T202 的 SAC（ee）3 萬步達評估集 90 %、4 萬步首次 100 %）。"""
    log = train(algo="sac", action_mode="ee", task="reach", total_timesteps=10_000_000, wall_budget_s=seconds,
                eval_freq=2_000, eval_seeds=list(range(5000, 5010)), seed=0, name="demo_sac_ee", models_dir=out_dir)
    curve = [(int(c["timesteps"]), float(c["success_rate"])) for c in log.get("curve", [])]
    ev = eval_reach(out_dir / "demo_sac_ee_best.zip", seeds)
    ref = eval_reach(MODELS / "sac_ee_best.zip", seeds)
    return {"timesteps": int(log.get("timesteps", 0)), "wall_s": float(log.get("wall_s", 0.0)), "curve": curve,
            "demo": summarize(ev["rl"], "d_final"), "committed": summarize(ref["rl"], "d_final"),
            "planner": summarize(ev["planner"], "d_final")}


def save_video(path: Path, frames: dict) -> int:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    n = max(len(v) for v in frames.values())
    out = []
    for k in range(n):
        tiles = []
        for nm, lab in (("rl", "RL (SAC + demos)"), ("scripted", "scripted FSM")):
            f = frames[nm][min(k, len(frames[nm]) - 1)]
            im = Image.fromarray(np.asarray(f)[..., :3])
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, im.width, 22], fill=(20, 24, 32))
            d.text((8, 5), f"{lab}   t = {0.05 * min(k, len(frames[nm]) - 1):.2f} s", fill=(235, 238, 242))
            tiles.append(np.asarray(im))
        out.append(np.hstack(tiles))
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, out, fps=20, macro_block_size=8)
    return len(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=50, help="測試種子數（自 1000 起）")
    ap.add_argument("--model", default=None, help="取放模型名（models/<名>_best.zip；預設 models/T204_best.txt）")
    ap.add_argument("--check-report", action="store_true", help="逐回合比對 T204 報告資料 JSON")
    ap.add_argument("--train-seconds", type=float, default=0.0, help="> 0：先做 reach SAC 小規模訓練示範")
    ap.add_argument("--out-dir", type=Path, default=None, help="訓練輸出目錄（預設暫存目錄）")
    ap.add_argument("--json", type=Path, help="結果寫成 JSON")
    ap.add_argument("--video", type=Path, help="輸出 MP4：第一個測試種子 RL vs 腳本並排")
    a = ap.parse_args(argv)
    import torch

    torch.set_num_threads(1)  # 小網路單執行緒較快，也避免與 PyBullet 搶核心
    seeds = list(range(TEST_SEED0, TEST_SEED0 + a.n))
    out: dict = {"numpy": np.__version__, "seeds": [seeds[0], seeds[-1]]}
    rc = 0

    if a.train_seconds > 0:
        print(f"[1] 訓練示範：reach 任務 SAC，wall-time 預算 {a.train_seconds:g} s")
        with tempfile.TemporaryDirectory() as td:
            out_dir = a.out_dir or Path(td)
            out_dir.mkdir(parents=True, exist_ok=True)
            tr = demo_train(a.train_seconds, out_dir, seeds)
        print(f"    {tr['timesteps']} 步、{tr['wall_s']:.0f} s；學習曲線（步數, 評估集成功率）：{tr['curve']}")
        print(fmt("剛訓練的 SAC（reach）", tr["demo"], "終點距離"))
        print(fmt("已提交 sac_ee（reach）", tr["committed"], "終點距離"))
        print(fmt("IK＋五次多項式規劃", tr["planner"], "終點距離"))
        out["train_demo"] = tr

    name = a.model or best_place_model()
    print(f"[2] 取放任務評估：{name}（RL）vs 腳本有限狀態機，測試種子 {seeds[0]}–{seeds[-1]}（numpy {np.__version__}）")
    res = eval_place(name, seeds, frames_seed=seeds[0] if a.video else None)
    s_rl, s_fsm = summarize(res["rl"]), summarize(res["scripted"])
    pr = paired(res["rl"], res["scripted"])
    print(fmt(f"RL {name}", s_rl))
    print(fmt("腳本 FSM", s_fsm))
    print(f"    配對：兩者皆成功 {pr['both']}、只有 RL {pr['a_only']}、只有腳本 {pr['b_only']}、皆失敗 {pr['neither']}"
          f"（McNemar 精確 p = {pr['mcnemar_p']:.3g}）")
    print(f"    評估牆鐘：RL {res['wall_s']['rl']:.1f} s、腳本 {res['wall_s']['scripted']:.1f} s")
    out.update(model=name, rl=s_rl, scripted=s_fsm, paired=pr, wall_s=res["wall_s"],
               per_seed=[{"seed": r["seed"], "rl": r["success"], "scripted": q["success"]}
                         for r, q in zip(res["rl"], res["scripted"], strict=True)])

    if a.check_report:
        ck = check_report(name, res)
        print("[3] 對照 T204 報告資料（同種子逐回合）")
        for key, c in ck.items():
            print(f"    {key:<9s} 比對 {c['compared']} 回合：成敗相同 {c['same_success']}/{c['compared']}、"
                  f"放置誤差最大差 {c['max_abs_diff_e_xy_mm']:.3g} mm")
            if c["same_success"] != c["compared"]:
                rc = 1
        out["check_report"] = ck

    if a.video and res["frames"]:
        nf = save_video(a.video, res["frames"])
        print(f"    動畫：{a.video}（{nf} 幀）")
        out["video"] = str(a.video)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"    JSON：{a.json}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
