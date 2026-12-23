"""QA 2026-12-23：T602 第 5 輪訓練段的完整重現＋段邊界崩落的 2×2 受控分解。

A. 重現（驗證「數值來自實際執行、跨段接續可重現」）：由第 4 輪提交（git 43dc30c）的 checkpoint／best／紀錄出發，
   以未修改的 `budget.run_session` 重跑 rand_s0／s1／s2 第 4 段（552 000 → 690 000 步），與第 5 輪提交（git 1ac879c）的
   學習曲線逐點、checkpoint 張量逐位元比對。（既有證據只有第 0 段的逐點重現與第 1 段前 20 000 步。）

B. 段邊界分解（報告 §8 把續訓後的下降歸於「本協定（Adam／目標網路重設、σ 換新，各因素未分離）的代價」，
   而選項 B「另存 Adam 動差與 critic_target」的效益以此為前提）：第 4 段結束時記憶體內仍有完整狀態，
   由同一點 t0 = 690 000 分出 4 個分支各續訓 20 000 步，σ 皆為下一段的 s + 500（訓練情境與探索亂數相同）：

   | 分支 | Adam 動差、critic_target | 回放緩衝 | 對應 |
   |---|---|---|---|
   | v1         | 重設 | 清空，只剩示範 | 選項 A（目前協定；＝第 6 輪第 5 段的前 20 000 步） |
   | v2         | 保留 | 清空，只剩示範 | 選項 B（也是舊協定的狀態） |
   | reset_buf  | 重設 | 保留（示範＋138 000 步） | 只重設最佳化器與目標網路 |
   | continuous | 保留 | 保留 | 近似不中斷的訓練（只換環境與亂數） |

   評估：+4、+8、+10、+12、+16、+20 千步，評估集 5000–5049（50 回合）。

判定（2026-12-23 執行前訂定）：
* 主要量 D＝6 次續訓後評估的平均 − 續訓前最後 2 次（680 000、690 000）評估的平均。
* 選項 B 有效：v2 − v1 的 D 在 3 條鏈都 ≥ +0.10（同第 2 輪診斷 `DIAG_MARGIN`）；否則不支持以 B 消除崩落。
* 主效應（2×2）：最佳化器效應＝mean(v2, continuous) − mean(v1, reset_buf)；
  緩衝效應＝mean(reset_buf, continuous) − mean(v1, v2)；逐鏈列出，不做檢定（n = 3）。

C. 後續（看過 B 的結果後追加；門檻在執行前訂定）：B 顯示崩落來自清空回放緩衝，而完整緩衝每段 57 MB 無法入庫。
   由同一狀態測「選項 D」＝v1（最佳化器與目標網路重設）＋示範重填＋最近 N 筆線上轉移（float16 存檔再讀回）：
   buf40k（N = 40 000）、buf20k（N = 20 000）。判定有效：D(bufN) − D(v1) 在 3 條鏈都 ≥ +0.10。

PYTHONPATH=. python3 scripts/qa_t9_boundary.py partial [行程數=4]   # C → docs/qa/data/2026-12-23_T602_partial_buffer.json
PYTHONPATH=. python3 scripts/qa_t9_boundary.py [行程數=3]   # A＋B； QA_CACHE 指定暫存目錄 → docs/qa/data/2026-12-23_T602_boundary2x2.json
"""

from __future__ import annotations

import copy
import json
import os
import pickle
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("QA_CACHE", "/tmp/qa_t9_cache"))
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-23_T602_boundary2x2.json"
SRC, REF = "43dc30c", "1ac879c"  # 第 4 輪（輸入）、第 5 輪（比對對象）
CHAINS = ("rand_s0", "rand_s1", "rand_s2")
CELLS = {"v1": (False, False), "v2": (True, False), "reset_buf": (False, True), "continuous": (True, True)}
PARTIAL = {"buf40k": 40_000, "buf20k": 20_000}  # C：最近 N 筆線上轉移（float16）
OUT_C = OUT.with_name("2026-12-23_T602_partial_buffer.json")
T0, N_STEPS = 690_000, 20_000
EVAL_AT = (4_000, 8_000, 10_000, 12_000, 16_000, 20_000)
SKIP = ("wall_cum_s", "eval_s")  # 牆鐘欄位


def git_file(commit: str, path: str) -> bytes:
    return subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout


def full_state(model) -> dict:
    return copy.deepcopy({
        "actor": model.actor.state_dict(), "critic": model.critic.state_dict(),
        "critic_target": model.critic_target.state_dict(), "log_ent_coef": model.log_ent_coef.detach(),
        "opt_actor": model.actor.optimizer.state_dict(), "opt_critic": model.critic.optimizer.state_dict(),
        "opt_ent": model.ent_coef_optimizer.state_dict()})


def segment(chain: str) -> dict:
    """第 4 段重跑（run_session 不改），結束後存完整狀態（含回放緩衝）供分支使用。"""
    import torch

    from sixaxis import budget as B

    out = CACHE / f"{chain}_segment.json"
    if out.exists():
        return json.loads(out.read_text())
    c = B.Chain.parse(chain)
    d = CACHE / chain
    d.mkdir(parents=True, exist_ok=True)
    for f in (f"{chain}_ckpt.pt", f"{chain}_best.pt", f"{chain}_log.json"):
        (d / f).write_bytes(git_file(SRC, f"models/t602/{f}"))
    grabbed = []
    orig = B._new_model
    B._new_model = lambda *a, **k: (lambda r: (grabbed.append(r[0]), r)[1])(orig(*a, **k))
    t = time.perf_counter()
    try:
        res = B.run_session(c.task, c.seed, models_dir=d)
    finally:
        B._new_model = orig
    model = grabbed[-1]
    assert int(model.num_timesteps) == T0
    torch.save(full_state(model), CACHE / f"{chain}_state.pt")
    rb = model.replay_buffer
    with open(CACHE / f"{chain}_buffer.pkl", "wb") as fh:
        pickle.dump({k: getattr(rb, k)[:rb.pos].copy() for k in
                     ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")}
                    | {"pos": rb.pos, "full": rb.full}, fh)
    new = json.loads((d / f"{chain}_log.json").read_text())
    ref = json.loads(git_file(REF, f"models/t602/{chain}_log.json"))
    (CACHE / "ref").mkdir(exist_ok=True)
    rp = CACHE / "ref" / f"{chain}_ckpt.pt"
    rp.write_bytes(git_file(REF, f"models/t602/{chain}_ckpt.pt"))
    a, b = torch.load(d / f"{chain}_ckpt.pt", weights_only=True), torch.load(rp, weights_only=True)
    strip = lambda p: {k: v for k, v in p.items() if k not in SKIP}  # noqa: E731
    na, nb = [strip(p) for p in new["curve"]], [strip(p) for p in ref["curve"]]
    seg = [i for i, p in enumerate(nb) if p["timesteps"] > 552_000]
    r = {"chain": chain, "wall_s": time.perf_counter() - t, "step_ms": res["step_ms"],
         "n_curve": len(nb), "n_segment_evals": len(seg), "same_len": len(na) == len(nb),
         "segment_evals_identical": sum(na[i] == nb[i] for i in seg),
         "ckpt_tensors": sum(len(a[k]) for k in ("actor", "critic")),
         "ckpt_tensors_identical": sum(bool(torch.equal(a[k][q], b[k][q])) for k in ("actor", "critic") for q in b[k]),
         "log_ent_identical": bool(torch.equal(a["log_ent_coef"], b["log_ent_coef"])),
         "best_same": strip(new["best"]) == strip(ref["best"]),
         "before": [p["success_rate"] for p in nb[-2:]], "before_t": [p["timesteps"] for p in nb[-2:]],
         "buffer_pos": int(rb.pos)}
    out.write_text(json.dumps(r, indent=1))
    return r


def branch(args: tuple[str, str]) -> dict:
    chain, cell = args
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    from sixaxis import budget as B
    from sixaxis.rltrain import _prefill, evaluate

    out = CACHE / f"{chain}_{cell}.json"
    if out.exists():
        return json.loads(out.read_text())
    torch.set_num_threads(1)
    keep_opt, keep_buf = CELLS.get(cell, (False, False))
    c = B.Chain.parse(chain)
    cfg = B.config(c.task)
    t = time.perf_counter()
    env = Monitor(B.make_env(c.task, cfg["env_kwargs"]), info_keywords=("success",))
    eval_env = B.make_env(c.task, cfg["env_kwargs"])
    model, _ = B._new_model(c.task, env, c.seed + 500, cfg["hparams"])
    S = torch.load(CACHE / f"{chain}_state.pt", weights_only=False)
    B.load_weights(model, S)
    if keep_opt:
        model.critic_target.load_state_dict(S["critic_target"])
        model.actor.optimizer.load_state_dict(S["opt_actor"])
        model.critic.optimizer.load_state_dict(S["opt_critic"])
        model.ent_coef_optimizer.load_state_dict(S["opt_ent"])
    model.num_timesteps = T0
    if keep_buf:
        with open(CACHE / f"{chain}_buffer.pkl", "rb") as fh:
            D = pickle.load(fh)
        rb, n = model.replay_buffer, D["pos"]
        for k in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts"):
            getattr(rb, k)[:n] = D[k]
        rb.pos, rb.full = n, D["full"]
    else:
        _prefill(model, lambda: B.make_env(c.task, cfg["env_kwargs"]), cfg["demo_episodes"], cfg["demo_noise"], c.seed)
    if cell in PARTIAL:  # 示範之後接最近 N 筆線上轉移（同一段內的時間順序）
        with open(CACHE / f"{chain}_buffer.pkl", "rb") as fh:
            D = pickle.load(fh)
        rb, m = model.replay_buffer, PARTIAL[cell]
        a, b = rb.pos, D["pos"]
        for k in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts"):
            getattr(rb, k)[a:a + m] = D[k][b - m:b].astype(np.float16)
        rb.pos = a + m
    pos0 = int(model.replay_buffer.pos)
    curve = []

    class Cb(BaseCallback):
        def _on_step(self) -> bool:
            dt = int(self.model.num_timesteps) - T0
            if dt in EVAL_AT:
                m = evaluate(self.model, eval_env, cfg["eval_seeds"])
                curve.append({"dt": dt, "success_rate": m["success_rate"], "return_mean": m["return_mean"],
                              "ent_coef": float(np.exp(self.model.log_ent_coef.item()))})
                print(f"[{chain} {cell}] +{dt:6d} succ={m['success_rate']:.2f} ret={m['return_mean']:8.2f}", flush=True)
            return True

    model.learn(total_timesteps=N_STEPS, callback=Cb(), reset_num_timesteps=False)
    env.close()
    eval_env.close()
    r = {"chain": chain, "cell": cell, "keep_opt": keep_opt, "keep_buf": keep_buf, "buffer_pos0": pos0, "curve": curve,
         "wall_s": time.perf_counter() - t}
    out.write_text(json.dumps(r, indent=1))
    return r


def summary(segs: list[dict], br: list[dict]) -> dict:
    import stable_baselines3
    import torch

    M = {"src": SRC, "ref": REF, "t0": T0, "n_steps": N_STEPS, "eval_at": list(EVAL_AT),
         "cells": {k: {"keep_opt_target": a, "keep_buffer": b} for k, (a, b) in CELLS.items()},
         "versions": {"numpy": np.__version__, "torch": torch.__version__, "sb3": stable_baselines3.__version__},
         "segment_repro": {s["chain"]: s for s in segs}, "chains": {}}
    for s in segs:
        b0 = float(np.mean(s["before"]))
        cells = {r["cell"]: r for r in br if r["chain"] == s["chain"]}
        D = {k: float(np.mean([p["success_rate"] for p in r["curve"]])) - b0 for k, r in cells.items()}
        M["chains"][s["chain"]] = {
            "before": s["before"], "before_mean": b0, "D": D, "runs": cells,
            "v2_minus_v1": D["v2"] - D["v1"],
            "opt_effect": (D["v2"] + D["continuous"] - D["v1"] - D["reset_buf"]) / 2,
            "buf_effect": (D["reset_buf"] + D["continuous"] - D["v1"] - D["v2"]) / 2}
    C = M["chains"].values()
    M["mean"] = {"D": {k: float(np.mean([c["D"][k] for c in C])) for k in CELLS},
                 **{k: float(np.mean([c[k] for c in C])) for k in ("v2_minus_v1", "opt_effect", "buf_effect")}}
    M["option_B_supported"] = all(c["v2_minus_v1"] >= 0.10 - 1e-12 for c in C)
    return M


def partial(n: int) -> None:
    with get_context("spawn").Pool(n) as pool:
        br = list(pool.imap_unordered(branch, [(c, k) for k in PARTIAL for c in CHAINS], chunksize=1))
    B2 = json.loads(OUT.read_text())["chains"]
    M = {"t0": T0, "n_steps": N_STEPS, "eval_at": list(EVAL_AT), "keep_last": PARTIAL, "dtype": "float16", "chains": {}}
    for c in CHAINS:
        runs = {r["cell"]: r for r in br if r["chain"] == c}
        D = {k: float(np.mean([p["success_rate"] for p in r["curve"]])) - B2[c]["before_mean"] for k, r in runs.items()}
        M["chains"][c] = {"D": D, "D_v1": B2[c]["D"]["v1"], "D_reset_buf": B2[c]["D"]["reset_buf"], "runs": runs,
                          "gain_vs_v1": {k: v - B2[c]["D"]["v1"] for k, v in D.items()}}
    C = M["chains"].values()
    M["mean_gain_vs_v1"] = {k: float(np.mean([c["gain_vs_v1"][k] for c in C])) for k in PARTIAL}
    M["effective"] = {k: all(c["gain_vs_v1"][k] >= 0.10 - 1e-12 for c in C) for k in PARTIAL}
    OUT_C.write_text(json.dumps(M, indent=1, ensure_ascii=False))
    print(json.dumps({c: {k: v[k] for k in ("D", "D_v1", "D_reset_buf")} for c, v in M["chains"].items()}, indent=1))
    print(M["mean_gain_vs_v1"], M["effective"])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "partial":
        return partial(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    CACHE.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(n) as pool:
        segs = []
        for r in pool.imap(segment, CHAINS, chunksize=1):
            segs.append(r)
            print("== segment", {k: v for k, v in r.items()}, flush=True)
    with get_context("spawn").Pool(int(os.environ.get("QA_NPROC_B", n))) as pool:
        br = list(pool.imap_unordered(branch, [(c, k) for k in CELLS for c in CHAINS], chunksize=1))
    M = summary(segs, br)
    OUT.write_text(json.dumps(M, indent=1, ensure_ascii=False))
    for c, r in M["chains"].items():
        print(c, "before", r["before"], {k: [p["success_rate"] for p in v["curve"]] for k, v in r["runs"].items()},
              {k: round(v, 3) for k, v in r["D"].items()})
    print(json.dumps(M["mean"], indent=1), "option_B_supported", M["option_B_supported"])


if __name__ == "__main__":
    main()
