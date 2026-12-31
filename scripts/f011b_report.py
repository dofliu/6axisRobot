"""F011b 修正後手臂模型上的 RL 重新訓練（place 3 種子各一段）與產能結論更新。

設計（訓練前提交；看到結果後不修改，另外加做的分析在報告中標明）
------------------------------------------------------------------
環境設定（`sixaxis/drivetrain.py`）
  base   原模型（T204／T207／T602 用的 `PlaceEnv()`）
  full   轉子慣量＋單指 0.15 m/s（F011a 的主要條件，速度指令沒有加速度限制）
  train  full ＋ 速度指令的加速度上限 ACC_TRAIN ＋ 每軸位置誤差夾限 E_TRAIN ＋ 鬆爪接觸修正（`TRAIN_KW`）← 訓練與主要評估
訓練：T602 協定（`budget.run_session`，SAC＋100 個腳本示範）第 0 段 0 → 112 000 步，種子 0–2，只換環境；示範也在 train 環境收集。
  對照＝T602 三條 place 鏈同一段（112 000 步）結束時的 checkpoint（git b67c9251／2fcb4918／97f40d93；舊環境、同種子、同協定）。
  註：同種子只代表亂數種子相同，環境不同所以軌跡不成對；3 個種子的平均差只用來判斷有沒有明顯變差。
測試：T207 的 200 情境（1000–1199），`speedaudit.run_audit_episode`：
  new_last_s*／new_best_s*  新模型（段末／段內評估集最佳）在 train
  old_last_s*               舊 112 000 步 checkpoint 在 base（原環境）；另在 train（直接移植）
  t207_*                    T207 最終 place 模型在 train（只補上加速度限制，不重新訓練）
  scripted                  腳本基準在 base、full、train
判準：
  T1 可訓練性：段內 50 000–110 000 步的 7 次固定評估（每次 50 情境）成功率平均，三種子平均 新 − 舊 ≥ −0.10，
     而且段末模型在 200 情境的合併成功率 新 − 舊 ≥ −0.10 → 「沒有明顯變差」。任一不成立 → 「變差」。
  T2 物理合理性：new_last 三個模型合併，關節超過 180 deg/s 的回合 ≤ 10 %，而且力矩飽和的控制步 ≤ 1 %。
  T3 產能：train 環境中，最佳新模型（new_last／new_best 六個裡有效產能最高者）／腳本基準 的有效產能比 > 1，
     原判定與嚴格判定（超限即失敗）都要成立 → place 的 RL 產能優勢在修正後的模型上成立；否則 F011a 的「不可引用」維持。
     同時列出舊模型在 base 同步數的比值，用來區分「步數不足」與「模型修正」的影響。
訓練前看過的資料：6 個驗證種子（7000–7005）的腳本煙霧測試（三種環境皆 6/6 成功），以及舊鏈第一段的學習曲線。

PYTHONPATH=. python3 scripts/f011b_report.py --limits             # 加速度上限的依據（< 1 分鐘）
PYTHONPATH=. python3 scripts/f011b_report.py --train 0 1 2        # 3 行程平行，各約 30–45 分鐘 → models/f011b/
PYTHONPATH=. python3 scripts/f011b_report.py --eval               # 逐組快取，可續跑
PYTHONPATH=. python3 scripts/f011b_report.py --analyse            # → docs/test-reports/data/<TAG>.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from sixaxis import budget as B  # noqa: E402
from sixaxis import compare as C  # noqa: E402
from sixaxis import drivetrain as DT  # noqa: E402
from sixaxis import speedaudit as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAG = "2026-12-31_F011b"
DATA = ROOT / "docs" / "test-reports" / "data"
CACHE = Path(os.environ.get("F011B_CACHE", ROOT / "data" / "f011b_runs"))
NEW, SNAP = ROOT / "models" / "f011b", CACHE / "snap"
SEEDS, CHUNK = (0, 1, 2), 25
FULL = {"rotor": 1.0, "finger_vmax": DT.V_FINGER}
ENVS = {"base": {}, "full": FULL, "train": DT.TRAIN_KW}
T207 = C.RL_MODELS["place"]
GROUPS = ([("train", f"new_last_s{s}") for s in SEEDS] + [("train", f"new_best_s{s}") for s in SEEDS]
          + [(e, f"old_last_s{s}") for e in ("base", "train") for s in SEEDS] + [("train", f"t207_{m}") for m in T207]
          + [(e, "scripted") for e in ENVS])


# ---------------------------------------------------------------------- 加速度上限
def limits(n: int = 400, seed: int = 0) -> dict:
    """工作區內（取放物件與目標的 xy 範圍、TCP 高度 0.02–0.35 m、工具朝下）每軸最大可用加速度
    (τ_max − |g|)/(M_jj + D_j) 的最小值，以及所有軸同時以 ACC_TRAIN 加速（最壞符號）時的 |τ|/τ_max。"""
    import pybullet as pb

    from sixaxis.rlpick import tcp_pose
    from sixaxis.rlplace import PlaceEnv

    env = PlaceEnv(**DT.TRAIN_KW)
    rng, rb, D = np.random.default_rng(seed), env.robot, DT.rotor_inertia(1.0)
    acc, need, k = np.full(6, np.inf), 0.0, 0
    lo, hi = np.minimum(env.obj_low, env.goal_low), np.maximum(env.obj_high, env.goal_high)
    a, z8 = np.asarray(DT.ACC_TRAIN), [0.0] * 8
    try:
        while k < n:
            sol = rb.ik(tcp_pose([*rng.uniform(lo, hi), rng.uniform(0.02, 0.35)]), q_ref=env.q_home)
            if not sol:
                continue
            k += 1
            q8 = [*sol[0].tolist(), 0.0, 0.0]  # 含夾爪質量（PyBullet 的逆動力學模型）
            M = np.array(pb.calculateMassMatrix(env.id_body, q8, physicsClientId=env.id_cid))[:6, :6]
            g = np.array(pb.calculateInverseDynamics(env.id_body, q8, z8, z8, physicsClientId=env.id_cid))[:6]
            acc = np.minimum(acc, (rb.tau_max - np.abs(g)) / (np.diag(M) + D))
            need = max(need, float(np.max((np.abs(M) @ a + D * a + np.abs(g)) / rb.tau_max)))
    finally:
        env.close()
    return {"n": n, "acc_avail": acc.tolist(), "acc_train": list(DT.ACC_TRAIN), "ratio": (a / acc).tolist(),
            "worst_tau_ratio": need, "e_train": list(DT.E_TRAIN), "e_old": 0.30}


# ---------------------------------------------------------------------- 訓練與評估
def _train_job(seed: int) -> dict:
    return B.run_session("place", seed, NEW, snap_dir=SNAP, env_kwargs=DT.TRAIN_KW)


def _policy(env, name: str):
    if name == "scripted":
        from sixaxis.rlplace import ScriptedPlacePolicy

        return ScriptedPlacePolicy(env)
    from sixaxis.rltrain import SB3Policy

    kind, s = name.rsplit("_s", 1)
    if name.startswith("t207_"):
        import torch

        model, _ = B._new_model("place", env, 0, {}, buffer_size=1)
        model.policy.actor.load_state_dict(B.old_actor("place", int(s)))
        assert name[5:] == B.OLD_RL["place"].format(s), torch.__version__
    elif kind == "new_best":
        model = B.load_actor(NEW / f"place_s{s}_best.pt", "place", env)
    else:
        import torch

        p = NEW / f"place_s{s}_ckpt.pt" if kind == "new_last" else CACHE / "old" / f"place_s{s}_112000.pt"
        ck = torch.load(p, weights_only=True)
        assert ck["num_timesteps"] == 112_000, p
        model, _ = B._new_model("place", env, 0, {}, buffer_size=1)
        model.policy.actor.load_state_dict(ck["actor"])
    return SB3Policy(model)


def _eval_job(a) -> str:
    env_name, name, i = a
    out = CACHE / f"ev_{env_name}_{name}_{i}.json"
    if not out.exists():
        import torch

        torch.set_num_threads(1)
        env = B.make_env("place", ENVS[env_name])
        pol = _policy(env, name)
        rows = [A.run_audit_episode("place", env, pol, s) for s in C.SEEDS[i:i + CHUNK]]
        env.close()
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.rename(out)
    return f"{env_name} {name} {i}"


def pool(fn, jobs, procs: int) -> list:
    t0, out = time.time(), []
    with get_context("spawn").Pool(procs) as p:
        for k, r in enumerate(p.imap_unordered(fn, jobs)):
            out.append(r)
            if k % 8 == 0 or k == len(jobs) - 1:
                print(f"{time.time() - t0:7.1f}s {k + 1}/{len(jobs)} {r if isinstance(r, str) else r.get('name')}", flush=True)
    return out


def rows_of(env: str, name: str) -> list[dict]:
    r = [x for i in range(0, 200, CHUNK) for x in json.loads((CACHE / f"ev_{env}_{name}_{i}.json").read_text())]
    assert [x["seed"] for x in r] == C.SEEDS
    return r


# ---------------------------------------------------------------------- 分析
def curve(d: Path, s: int) -> list[dict]:
    log = json.loads((d / f"place_s{s}_log.json").read_text())
    return [{k: c[k] for k in ("timesteps", "success_rate", "return_mean")} for c in log["curve"] if c["timesteps"] <= 112_000]


def group_summary(rows: list[dict]) -> dict:
    from sixaxis import cost

    s, sp, n = C.summarize(rows), A.summarize_speed(rows), len(rows)
    st = A.strict(rows)
    return {"success": A.rate(s["k"], n), "strict": sp["strict"], "over": sp["over"], "peak_median": sp["peak_median"], "peak_max": sp["peak_max"],
            "t_cycle": s["t_cycle_mean"], "acc_mm": s["acc_mm_mean"], "E_cycle": s["E_cycle_mean"], "collision": s["collision_rate"],
            "sat_ep": A.rate(sum(r["speed"]["sat_steps"] > 0 for r in rows), n),
            "sat_frac": sum(r["speed"]["sat_steps"] for r in rows) / sum(r["steps"] for r in rows),
            "rate": cost.effective_throughput(rows), "rate_strict": cost.effective_throughput(st)}


def analyse() -> dict:
    from sixaxis.stats import cluster_diff_ci, paired_diff_ci

    R = {f"{e}/{n}": rows_of(e, n) for e, n in GROUPS}
    G = {k: group_summary(v) for k, v in R.items()}
    cn, co = {s: curve(NEW, s) for s in SEEDS}, {s: curve(B.T602_DIR, s) for s in SEEDS}
    win = lambda c: float(np.mean([x["success_rate"] for x in c if 50_000 <= x["timesteps"] <= 110_000]))  # noqa: E731
    wn, wo = [win(cn[s]) for s in SEEDS], [win(co[s]) for s in SEEDS]
    ok = lambda k: [r["success"] for r in R[k]]  # noqa: E731
    pn, po = np.array([ok(f"train/new_last_s{s}") for s in SEEDS], float), np.array([ok(f"base/old_last_s{s}") for s in SEEDS], float)
    d_ci = cluster_diff_ci(po.T, pn.T)
    T1 = {"window_new": wn, "window_old": wo, "d_window": float(np.mean(wn) - np.mean(wo)), "test_new": float(pn.mean()), "test_old": float(po.mean()),
          "d_test": float(pn.mean() - po.mean()), "ci_test": d_ci,
          "d_seed": [paired_diff_ci(int(np.sum(po[i] > pn[i])), int(np.sum(po[i] < pn[i])), po.shape[1]) for i in range(3)]}
    T1["hold"] = bool(T1["d_window"] >= -0.10 and T1["d_test"] >= -0.10)
    ln = [r for s in SEEDS for r in R[f"train/new_last_s{s}"]]
    T2 = {"over": A.rate(sum(r["speed"]["over"] for r in ln), len(ln)), "sat_frac": sum(r["speed"]["sat_steps"] for r in ln) / sum(r["steps"] for r in ln)}
    T2["hold"] = bool(T2["over"]["rate"] <= 0.10 and T2["sat_frac"] <= 0.01)

    def ratio(env, names, key):
        best = max(names, key=lambda n: G[f"{env}/{n}"][key])
        return {"best": best, "ratio": G[f"{env}/{best}"][key] / G[f"{env}/scripted"][key]}

    new = [f"new_{k}_s{s}" for k in ("last", "best") for s in SEEDS]
    old, t2 = [f"old_last_s{s}" for s in SEEDS], [f"t207_{m}" for m in T207]
    T3 = {k: {"new": ratio("train", new, k), "old_base": ratio("base", old, k), "old_train": ratio("train", old, k), "t207_train": ratio("train", t2, k)}
          for k in ("rate", "rate_strict")}
    T3["hold"] = all(T3[k]["new"]["ratio"] > 1 for k in ("rate", "rate_strict"))
    slim = {k: [{q: r[q] for q in ("seed", "success", "t_cycle", "acc_mm", "steps", "tau_max")} | {"peak": r["speed"]["peak"], "over": r["speed"]["over"], "sat": r["speed"]["sat_steps"]}
                for r in v] for k, v in R.items()}
    log = [json.loads((NEW / f"place_s{s}_log.json").read_text()) for s in SEEDS]
    old_out = DATA / f"{TAG}.json"
    M = json.loads(old_out.read_text()) if old_out.exists() else {}
    import torch

    M |= {"tag": TAG, "numpy": np.__version__, "torch": torch.__version__, "groups": G, "curve_new": cn, "curve_old": co, "T1": T1, "T2": T2, "T3": T3, "rows": slim,
          "limits": limits(), "train": [{"seed": x["seed"], "wall_s": x["sessions"][0]["wall_s"], "demo": x["sessions"][0]["demo"], "best": x["best"]} for x in log]}
    old_out.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limits", action="store_true")
    ap.add_argument("--train", type=int, nargs="*")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--skip-new", action="store_true", help="--eval 只跑不需要新模型的組別（訓練期間可先跑）")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.limits:
        print(json.dumps(limits(), indent=1))
    if a.train:
        for r in pool(_train_job, a.train, len(a.train)):
            print(r)
    if a.eval:
        pool(_eval_job, [(e, n, i) for e, n in GROUPS if not (a.skip_new and n.startswith("new_"))
                         for i in range(0, 200, CHUNK)], a.procs)
    if a.analyse:
        M = analyse()
        for k, g in M["groups"].items():
            print(f"{k:32s} succ {g['success']['rate']:.3f} strict {g['strict']['rate']:.3f} over {g['over']['rate']:.3f} sat {g['sat_frac']:.4f} "
                  f"t {g['t_cycle'] or 0:.2f} rate {g['rate']:.0f}/{g['rate_strict']:.0f}")
        for k in ("T1", "T2", "T3"):
            print(k, json.dumps(M[k]))


if __name__ == "__main__":
    main()
