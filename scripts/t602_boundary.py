"""T602 段邊界診斷：續訓後的評估集成功率崩落是否來自 Adam 動差歸零（受控、單一鏈個案）。

第 2 輪觀察（docs/test-reports/2026-12-22_T602.md §5.3）：本協定續訓後 rand_s0／rand_s2 的評估集成功率
由 0.24／0.48 掉到 0.02／0.10（+12 000 步），之後才恢復；舊協定（保留 Adam 動差與目標網路）同位置只有小幅下降。
兩協定續訓時回放緩衝都只剩示範，差別在 Adam 動差歸零、critic_target ← critic 與種子 σ。

本診斷由第 0 段結束的 checkpoint（git b67c925 的 models/t602/<鏈>_ckpt.pt，t = 138 000；rand_s0 4 個變體、
rand_s2 2 個變體）接續 20 000 步，只改學習率時程（其他與 `budget.run_session` 第 1 段完全相同：σ = s + 100、
示範重填、權重載入）：

* reset        ＝本協定（對照；應逐位元重現第 2 輪紀錄 t = 140 000／150 000 的評估值）
* adam_warm    ＝前 2 000 步三個最佳化器 lr = 0（權重不動，只累積 Adam 一、二階動差），之後 lr 照常
* lr_warmup    ＝前 5 000 步 lr 由 0 線性升到 3e-4（三個最佳化器）
* critic_first ＝前 5 000 步只更新 critic（actor 與溫度 lr = 0，但動差照常累積）

Adam 的第一步 Δθ = −lr·m̂/(√v̂+ε)，偏差修正後 m̂/√v̂ = g/|g| = ±1：動差歸零後的前幾百步每個參數都以約 lr
的幅度移動（與梯度大小無關），穩態時 |m̂|/√v̂ < 1（Kingma & Ba 2015, §2–3）。lr = 0 的暖機讓 v̂ 先估到梯度尺度。

判定（scripts/t602_write_md.py `DIAG_MARGIN`）：adam_warm 的續訓後平均（+4 000 步起；+2 000 時權重尚未改變）
須在兩條鏈都比 reset 高 ≥ 0.10 才改協定。此門檻在 rand_s2 跑完前訂定（當時已看到 rand_s0 全部與 rand_s2 前 3–4 次
評估），不是完全預先登錄。結果（2026-12-22）：rand_s0 +0.22、rand_s2 +0.04 → 不改協定。

PYTHONPATH=. python3 scripts/t602_boundary.py            # 6 個 (鏈, 變體) 平行（4 核，≈ 14 分鐘）→ JSON＋圖
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAG = "2026-12-22_T602_boundary"
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
SRC_COMMIT = "b67c925"  # 第 1 輪提交：rand_s0 第 0 段結束的 checkpoint
T0, N_STEPS = 138_000, 20_000
EVAL_AT = (2_000, 4_000, 8_000, 12_000, 16_000, 20_000)
VARIANTS = ("reset", "adam_warm", "lr_warmup", "critic_first")
JOBS = [("rand_s0", v) for v in VARIANTS] + [("rand_s2", v) for v in ("reset", "adam_warm")]


def factors(variant: str, dt: int) -> tuple[float, float, float]:
    """(actor, critic, 溫度) 的 lr 倍率；dt＝本段已走步數（SB3 在第 dt 步的梯度更新前呼叫）。"""
    if variant == "adam_warm":
        f = 0.0 if dt <= 2_000 else 1.0
        return f, f, f
    if variant == "lr_warmup":
        f = min(1.0, dt / 5_000)
        return f, f, f
    if variant == "critic_first":
        f = 0.0 if dt <= 5_000 else 1.0
        return f, 1.0, f
    return 1.0, 1.0, 1.0


def run(args) -> dict:
    chain, variant, ckpt_path, out = args
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    from sixaxis import budget as B
    from sixaxis.rltrain import _prefill, evaluate

    torch.set_num_threads(1)
    c = B.Chain.parse(chain)
    cfg = B.config(c.task)
    k = 1
    sigma = c.seed + 100 * k
    t_start = time.perf_counter()
    env = Monitor(B.make_env(c.task, cfg["env_kwargs"]), info_keywords=("success",))
    eval_env = B.make_env(c.task, cfg["env_kwargs"])
    model, _ = B._new_model(c.task, env, sigma, cfg["hparams"])
    ck = torch.load(ckpt_path, weights_only=True)
    assert int(ck["num_timesteps"]) == T0
    B.load_weights(model, ck)
    model.num_timesteps = T0
    _prefill(model, lambda: B.make_env(c.task, cfg["env_kwargs"]), cfg["demo_episodes"], cfg["demo_noise"], c.seed)
    lr_log = []
    if variant != "reset":
        orig = model._update_learning_rate

        def upd(optimizers):
            orig(optimizers)  # 先設為原時程（常數 3e-4）
            fs = factors(variant, int(model.num_timesteps) - T0)
            for opt, f in zip(optimizers, fs):
                for g in opt.param_groups:
                    g["lr"] *= f
            dt = int(model.num_timesteps) - T0
            if dt in (1, 2_000, 2_001, 2_500, 5_000, 5_001) or dt % 5_000 == 0:
                lr_log.append([dt] + [float(o.param_groups[0]["lr"]) for o in optimizers])

        model._update_learning_rate = upd
    curve = []

    class Cb(BaseCallback):
        def _on_step(self) -> bool:
            dt = int(self.model.num_timesteps) - T0
            if dt in EVAL_AT:
                m = evaluate(self.model, eval_env, cfg["eval_seeds"])
                curve.append({"dt": dt, "success_rate": m["success_rate"], "return_mean": m["return_mean"],
                              "ent_coef": float(np.exp(self.model.log_ent_coef.item()))})
                print(f"[{chain} {variant}] +{dt:6d} succ={m['success_rate']:.2f} ret={m['return_mean']:8.2f}", flush=True)
            return True

    model.learn(total_timesteps=N_STEPS, callback=Cb(), reset_num_timesteps=False)
    env.close()
    eval_env.close()
    r = {"chain": chain, "variant": variant, "curve": curve, "lr_log": lr_log, "wall_s": time.perf_counter() - t_start}
    Path(out).write_text(json.dumps(r))  # 先存原始結果（後處理失敗不必重跑）
    return r


def plot(M: dict) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(M["chains"])
    fig, axes = plt.subplots(1, len(names), figsize=(6.2 * len(names), 4), squeeze=False)
    for ax, name in zip(axes[0], names):
        C = M["chains"][name]
        ax.axhline(C["before"], color="k", lw=0.8, ls=":",
                   label=f"last eval before resume (t={C['before_t']:,d}) {C['before']:.2f}")
        for i, v in enumerate(VARIANTS):
            if v not in C["runs"]:
                continue
            cv = C["runs"][v]["curve"]
            ax.plot([c["dt"] for c in cv], [c["success_rate"] for c in cv], marker="o", ms=4, color=f"C{i}", label=v)
        ob = C.get("old_boundary")
        if ob:
            ax.plot([a[0] for a in ob["after"]], [a[1] for a in ob["after"]], "k--", marker="x", lw=1,
                    label=f"old protocol {C['old_model']} (resume at {ob['t0']:,d}, before {ob['before']:.2f})")
        ax.set_xlabel(f"steps after resume (t0 = {T0:,d})")
        ax.set_ylabel("eval-set success (seeds 5000-5049)")
        ax.set_title(f"T602 session boundary: {name}")
        ax.set_ylim(-0.02, 1.0)
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = MEDIA / f"{TAG}.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p.name


def main():
    scratch = Path(os.environ.get("T602_SCRATCH", "/tmp")) / "t602_boundary"
    scratch.mkdir(parents=True, exist_ok=True)
    jobs = []
    for chain, v in JOBS:
        ck = scratch / f"{chain}_ckpt_{SRC_COMMIT}.pt"
        if not ck.exists():
            ck.write_bytes(subprocess.run(["git", "show", f"{SRC_COMMIT}:models/t602/{chain}_ckpt.pt"], cwd=ROOT,
                                          capture_output=True, check=True).stdout)
        out = scratch / f"{chain}_{v}.json"
        if not out.exists():
            jobs.append((chain, v, str(ck), str(out)))
    t0 = time.perf_counter()
    if jobs:
        with get_context("spawn").Pool(min(len(jobs), 6)) as pool:
            for r in pool.imap_unordered(run, jobs):
                print(f"== {r['chain']} {r['variant']} {r['wall_s']:.0f} s", flush=True)
    sys.path.insert(0, str(ROOT / "scripts"))
    import stable_baselines3
    import torch
    from t602_report import OLD, old_boundaries

    from sixaxis.rltrain import MODELS

    M = {"tag": TAG, "t0": T0, "n_steps": N_STEPS, "src_commit": SRC_COMMIT, "eval_at": list(EVAL_AT),
         "variants": list(VARIANTS), "jobs": [list(j) for j in JOBS], "wall_s": time.perf_counter() - t0,
         "versions": {"numpy": np.__version__, "torch": torch.__version__, "sb3": stable_baselines3.__version__},
         "chains": {}}
    for chain in dict.fromkeys(c for c, _ in JOBS):
        log = json.loads((ROOT / "models" / "t602" / f"{chain}_log.json").read_text())
        by_t = {c["timesteps"]: c for c in log["curve"]}
        before = [c for c in log["curve"] if c["timesteps"] <= T0][-1]
        runs = {v: json.loads((scratch / f"{chain}_{v}.json").read_text()) for c_, v in JOBS if c_ == chain}
        repro = []
        for c in runs["reset"]["curve"]:
            t = T0 + c["dt"]
            if t in by_t:
                a, b = [c["success_rate"], c["return_mean"]], [by_t[t]["success_rate"], by_t[t]["return_mean"]]
                repro.append({"t": t, "diag": a, "round2": b, "same": a == b})
        old = old_boundaries(json.loads((MODELS / f"{OLD[chain]}_log.json").read_text())["curve"])
        M["chains"][chain] = {"before": before["success_rate"], "before_t": before["timesteps"], "runs": runs,
                              "repro_reset_vs_round2": repro, "old_model": OLD[chain],
                              "old_boundary": old[0] if old else None,
                              "mean_after": {v: float(np.mean([c["success_rate"] for c in r["curve"]]))
                                             for v, r in runs.items()},
                              "min_after": {v: float(min(c["success_rate"] for c in r["curve"])) for v, r in runs.items()}}
    M["figure"] = plot(M)
    (DATA / f"{TAG}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False))
    for chain, C in M["chains"].items():
        print(chain, "before", C["before"], {v: [c["success_rate"] for c in r["curve"]] for v, r in C["runs"].items()})
        print("  repro", [(r["t"], r["same"]) for r in C["repro_reset_vs_round2"]])


if __name__ == "__main__":
    main()
