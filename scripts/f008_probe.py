"""F008a：T602 段邊界的跨段回放緩衝——不需存檔的「重新收集」（協定 v3r）與存檔（v3）的短程受控試驗。

QA 2026-12-23（docs/qa/2026-12-23.md §3.3）：由 690 000 步的同一狀態續訓 20 000 步，清空回放緩衝使 randplace 的評估集
成功率下降（D 平均 −0.264），另存最近 40 000 筆線上轉移（v3）補回約 60 %，但每段要入庫約 2 MB。
本試驗測一個不需入庫的替代：續訓開始時以 checkpoint 的隨機性策略重新收集 N 筆轉移（不做梯度更新）放進緩衝（v3r）。

設計（同 QA B／C 部分的起點、評估與主要量；其餘條件同 `budget.run_session` 第 5 段的前 20 000 步）：
* 起點：git 1ac879c 的 rand_s0／s1／s2 checkpoint（t0 = 690 000，只有權重）；critic_target ← critic、Adam 動差歸零、
  示範 16 000 筆重填；評估 +4／+8／+10／+12／+16／+20 千步（評估集 5000–5049，50 回合）。
* 組別：v1（清空）、refill40k（N = 40 000）。
* 續訓種子：σ = s + 500（同 QA，v1 直接引用 QA 的結果；本次以 check 組重跑前 4 000 步確認逐位元相同）與
  σ' = s + 550（重複試驗：v1、refill40k）——QA 每格只有一次，沒有同條件重複試驗的變異可比較。
* 主要量 D＝6 次續訓後評估的平均 − 續訓前最後 2 次評估的平均；gain ＝ D(組) − D(v1)（同鏈、同 σ）。

判定（2026-12-24 執行前訂定）：
* 主要判定（同 QA 的選項 D）：refill40k 在 σ = s + 500 的 gain 在 3 條鏈都 ≥ +0.10 → v3r（N = 40 000）有效。
* 重複試驗：兩個 σ 平均的 gain 在 3 條鏈都 ≥ +0.10 → 結論不依賴單一續訓種子。
* σ' 與 σ 的 D(v1) 之差用來描述重複試驗的變異。
* 原計畫另有只作描述的 refill100k（N = 100 000，3 個執行）：4 行程平行時每步約 35 ms，全部執行會超過單次 40 分鐘的訓練上限，
  在它開始執行之前移除（移除時看過的結果：3 個 check 執行、rand_s0 的 refill40k +4k／+8k 與 v1 σ' +4k；判定組別與門檻不變）。

PYTHONPATH=. python3 scripts/f008_probe.py [行程數=4]   # ≈ 40 分鐘（4 核）；F008_CACHE 指定暫存目錄
                                                       # → docs/test-reports/data/2026-12-24_F008a.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qa_t9_boundary import CHAINS, EVAL_AT, REF, ROOT, T0, git_file  # noqa: E402

TAG = "2026-12-24_F008a"
CACHE = Path(os.environ.get("F008_CACHE", "/tmp/f008_cache"))
OUT = ROOT / "docs" / "test-reports" / "data" / f"{TAG}.json"
QA = ROOT / "docs" / "qa" / "data"
SESSION_K = 5  # 690 000 步起的段
CELLS = {"v1": 0, "refill40k": 40_000, "refill138k": 138_000}  # refill138k 由 F008b 使用（scripts/f008b_probe.py）
# (組別, σ 偏移, 續訓步數)；依序派工：檢查與主要判定在前
PLAN = [("v1", 500, 4_000), ("refill40k", 500, 20_000), ("v1", 550, 20_000), ("refill40k", 550, 20_000)]
JOBS = [(c, *p) for p in PLAN for c in CHAINS]


def key(cell: str, off: int, n: int) -> str:
    return f"{cell}_s{off}" + ("_check" if n < max(EVAL_AT) else "")


def job(args: tuple[str, str, int, int]) -> dict:
    import io

    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    from sixaxis import budget as B
    from sixaxis.rltrain import _prefill, _warmup, evaluate

    chain, cell, off, n_steps = args
    out = CACHE / f"{chain}_{key(cell, off, n_steps)}.json"
    if out.exists():
        return json.loads(out.read_text())
    torch.set_num_threads(1)
    c = B.Chain.parse(chain)
    cfg = B.config(c.task)
    t = time.perf_counter()

    def mk():
        return B.make_env(c.task, cfg["env_kwargs"])

    env, eval_env = Monitor(mk(), info_keywords=("success",)), mk()
    model, _ = B._new_model(c.task, env, c.seed + off, cfg["hparams"])
    ck = torch.load(io.BytesIO(git_file(REF, f"models/t602/{chain}_ckpt.pt")), weights_only=True)
    assert int(ck["num_timesteps"]) == T0
    B.load_weights(model, ck)
    model.num_timesteps = T0
    _prefill(model, mk, cfg["demo_episodes"], cfg["demo_noise"], c.seed)
    rb, n_demo = model.replay_buffer, int(model.replay_buffer.pos)
    refill, size = None, None
    if CELLS[cell]:
        refill = _warmup(model, mk, CELLS[cell], c.seed, B.refill_seed0(c.seed, SESSION_K))
        size = {"n": 40_000, "bytes": len(B.pack_tail(rb, 40_000, n_demo))}
    pos0, curve = int(rb.pos), []

    class Cb(BaseCallback):
        def _on_step(self) -> bool:
            dt = int(self.model.num_timesteps) - T0
            if dt in EVAL_AT:
                m = evaluate(self.model, eval_env, cfg["eval_seeds"])
                curve.append({"dt": dt, "success_rate": m["success_rate"], "return_mean": m["return_mean"],
                              "ent_coef": float(np.exp(self.model.log_ent_coef.item()))})
                torch.save(B._clone(self.model.policy.actor.state_dict()),
                           CACHE / f"{chain}_{key(cell, off, n_steps)}_{dt}.pt")
                print(f"[{chain} {key(cell, off, n_steps)}] +{dt:6d} succ={m['success_rate']:.2f} "
                      f"ret={m['return_mean']:8.2f} wall={time.perf_counter() - t:6.0f}s", flush=True)
            return True

    tl = time.perf_counter()
    model.learn(total_timesteps=n_steps, callback=Cb(), reset_num_timesteps=False)
    r = {"chain": chain, "cell": cell, "sigma": c.seed + off, "n_steps": n_steps, "n_demo": n_demo, "buffer_pos0": pos0,
         "refill": refill, "pack_refill": size,
         "pack_online": {"n": n_steps, "bytes": len(B.pack_tail(rb, n_steps, n_demo))},
         "curve": curve, "learn_s": time.perf_counter() - tl, "wall_s": time.perf_counter() - t}
    env.close()
    eval_env.close()
    out.write_text(json.dumps(r, indent=1))
    return r


def summary(runs: list[dict]) -> dict:
    import stable_baselines3
    import torch

    from sixaxis.budget import cpu_name

    q = json.loads((QA / "2026-12-23_T602_boundary2x2.json").read_text())["chains"]
    p = json.loads((QA / "2026-12-23_T602_partial_buffer.json").read_text())["chains"]
    M = {"tag": TAG, "ref": REF, "t0": T0, "eval_at": list(EVAL_AT), "cells": {x[0]: CELLS[x[0]] for x in PLAN}, "margin": 0.10,
         "versions": {"numpy": np.__version__, "torch": torch.__version__, "sb3": stable_baselines3.__version__,
                      "python": sys.version.split()[0], "cpu": cpu_name()}, "chains": {}}
    for c in CHAINS:
        R = {key(r["cell"], r["sigma"] - int(c[-1]), r["n_steps"]): r for r in runs if r["chain"] == c}
        b0 = q[c]["before_mean"]
        D = {k: float(np.mean([e["success_rate"] for e in r["curve"]])) - b0
             for k, r in R.items() if not k.endswith("_check")}
        D["v1_s500"] = q[c]["D"]["v1"]  # QA（同一計算；check 組確認）
        chk, ref = R["v1_s500_check"]["curve"], q[c]["runs"]["v1"]["curve"]
        same = [all(a[f] == b[f] for f in ("dt", "success_rate", "return_mean", "ent_coef")) for a, b in zip(chk, ref)]
        gain = {k: D[k] - D[f"v1_{k.rsplit('_', 1)[1]}"] for k in D if not k.startswith("v1")}
        M["chains"][c] = {
            "before": q[c]["before"], "before_mean": b0, "check_identical": bool(same) and all(same), "D": D, "gain": gain,
            "gain_refill40k_mean": (gain["refill40k_s500"] + gain["refill40k_s550"]) / 2,
            "qa": {"v1_curve": ref, "buf40k": p[c]["D"]["buf40k"], "buf20k": p[c]["D"]["buf20k"],
                   "reset_buf": q[c]["D"]["reset_buf"], "curves": {
                       "buf40k": p[c]["runs"]["buf40k"]["curve"], "reset_buf": q[c]["runs"]["reset_buf"]["curve"]}},
            "runs": R}
    C = list(M["chains"].values())
    M["mean"] = {"D": {k: float(np.mean([c["D"][k] for c in C])) for k in C[0]["D"]},
                 "gain": {k: float(np.mean([c["gain"][k] for c in C])) for k in C[0]["gain"]},
                 "qa_D": {k: float(np.mean([c["qa"][k] for c in C])) for k in ("buf20k", "buf40k", "reset_buf")}}
    M["effective"] = {"primary_refill40k_s500": all(c["gain"]["refill40k_s500"] >= 0.10 - 1e-12 for c in C),
                      "replicated_refill40k": all(c["gain_refill40k_mean"] >= 0.10 - 1e-12 for c in C)}
    M["v1_replicate_diff"] = {n: c["D"]["v1_s550"] - c["D"]["v1_s500"] for n, c in M["chains"].items()}
    return M


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    CACHE.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(n) as pool:
        runs = list(pool.imap_unordered(job, JOBS, chunksize=1))
    M = summary(runs)
    # 實際 wall：由各執行的結束時刻（快取檔 mtime）與耗時還原，重跑彙總時不變
    end = [(CACHE / f"{c}_{key(*p)}.json").stat().st_mtime for c, *p in JOBS]
    M["wall_s"] = max(end) - min(e - r["wall_s"] for e, r in zip(end, (job(j) for j in JOBS), strict=True))
    M["core_s"] = sum(r["wall_s"] for r in runs)
    OUT.write_text(json.dumps(M, indent=1, ensure_ascii=False))
    for c, r in M["chains"].items():
        print(c, "check", r["check_identical"], {k: round(v, 3) for k, v in r["D"].items()},
              {k: round(v, 3) for k, v in r["gain"].items()})
    print(json.dumps({k: M[k] for k in ("mean", "effective", "v1_replicate_diff", "wall_s", "core_s")}, indent=1))


if __name__ == "__main__":
    main()
