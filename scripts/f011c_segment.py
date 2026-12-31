"""F011c 由 T602 的 place checkpoint 在修正後環境接續訓練一段：能不能補回移植損失。

背景（F011b）：舊環境訓練的 T602 策略直接放進修正後環境（`drivetrain.TRAIN_KW`）就不再超速，但 200 測試情境的成功率由
0.917 降為 0.782；從頭訓練一段則只有 0.145。Dof 2026-12-31 同意不再於舊環境訓練 T602，改由現有 checkpoint 接續。

設計（訓練前提交；看到結果後不修改，另外加做的分析在報告中標明）
------------------------------------------------------------------
* 起點：models/t602/place_s{0,1,2}_ckpt.pt（560 000／560 000／448 000 步，舊環境訓練；`start_files` 核對 SHA-256）。
* 訓練：`budget.run_session` 的下一段（112 000 步），只把環境換成 TRAIN_KW。協定同 T602（v1）：actor、critic、log α 接續，
  Adam 動差重設，同一組種子的 100 個腳本示範在**新環境**重新收集，回放緩衝不接舊環境的轉移（動態不同）。
  紀錄從空白開始（舊環境的評估與 best 不能和新環境比較）；存於 models/f011c/，段末另存 40 000 筆轉移供以後接續。
* 對照：同一個 checkpoint 直接移植（不續訓），同情境配對。
* 主要量：驗證集 7000–7199（200 情境，與測試、學習曲線評估集不重疊）的成功率。時間點 P1…P5＝段起點後
  20 000、40 000、…、100 000 步（s2 為 22 000 … 102 000）與段末 112 000 步。單一時間點起伏可達 0.2 以上（F008／F009），
  所以比較**後段平均**＝P3、P4、P5、段末四點的平均；P1、P2 只描述續訓後的下降。
* 判準
  D1 補回損失：後段平均 − 直接移植，三鏈平均 ≥ +0.05，而且以情境為群集的 95 % 區間下界 > 0。
  D2 沒有鏈變差：每條鏈的後段平均 − 直接移植 ≥ −0.05。
  D3 物理合理性：段末策略在 T207 的 200 測試情境，超速回合 ≤ 1 %、力矩飽和的控制步 ≤ 1 %（三鏈合併）。
  D1–D3 都成立 → 建議 T602 後續改在修正後環境規劃；任一不成立 → T602 停在目前的預算點收尾。
  D4 產能（另外判定，不影響上面的建議）：測試情境中，段末策略對腳本的有效產能比，三鏈都 > 1 而且三鏈平均的情境抽樣區間下界 > 1
     → 可以說「這三條鏈在修正後環境的產能高於腳本」；否則不作此宣稱。
* 限制（事先知道）：續訓同時多了 112 000 步，無法分開「適應新環境」與「訓練更久」；三條鏈中 s0 的移植損失最大（0.935 → 0.570），
  平均值會受它主導，所以逐鏈列出。
訓練前看過的資料：F011b 的移植結果（測試情境）、F009b 同一批 checkpoint 在舊環境的驗證集成功率。

PYTHONPATH=. python3 scripts/f011c_segment.py --train      # 3 行程，約 40 分鐘；期間不並行其他工作
PYTHONPATH=. python3 scripts/f011c_segment.py --eval       # 4 行程，逐組快取，可續跑
PYTHONPATH=. python3 scripts/f011c_segment.py --analyse    # → docs/test-reports/data/<TAG>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f011b_report as F  # noqa: E402

from sixaxis import budget as B  # noqa: E402
from sixaxis import drivetrain as DT  # noqa: E402
from sixaxis import speedaudit as A  # noqa: E402

TAG, DATA = "2026-12-31_F011c", F.DATA
CACHE = Path(os.environ.get("F011C_CACHE", F.ROOT / "data" / "f011c_runs"))
DIR, SNAP = B.MODELS / "f011c", CACHE / "snap"
SEEDS, CHUNK = (0, 1, 2), 25
T0 = {0: 560_000, 1: 560_000, 2: 448_000}
R = B.TASKS["place"]["R"]
START_SHA = {0: "3e4bfce3ac1e4bac", 1: "ede47577a25632ed", 2: "d07b3cffaffe54b6"}
POINTS = ("P1", "P2", "P3", "P4", "P5", "end")
LATE = ("P3", "P4", "P5", "end")
AT = {s: {**{f"P{i + 1}": -(-t0 // 10_000) * 10_000 + 20_000 * (i + 1) for i in range(5)}, "end": t0 + R} for s, t0 in T0.items()}
SETS = {"val": list(range(7000, 7200)), "test": F.C.SEEDS}
GATE = {"D1": 0.05, "D2": -0.05, "D3": 0.01}
KEEP = ("seed", "success", "t_cycle", "acc_mm", "steps", "tau_max")


def start_files(s: int) -> None:
    """起點 checkpoint 複製到獨立目錄，並建立新環境的紀錄（已開始則不動）。"""
    DIR.mkdir(parents=True, exist_ok=True)
    name = f"place_s{s}"
    if (DIR / f"{name}_log.json").exists():
        return
    raw = (B.T602_DIR / f"{name}_ckpt.pt").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if not sha.startswith(START_SHA[s]):
        raise RuntimeError(f"{name}: T602 checkpoint 已改變（{sha[:12]}），請由 git 歷史取回")
    old = B.read_log(B.T602_DIR, name)
    if old["sessions"][-1]["t1"] != T0[s]:
        raise RuntimeError(f"{name}: 起點 {old['sessions'][-1]['t1']} ≠ {T0[s]}")
    log = {**old, "cfg": B._jsonable(B.config("place", env_kwargs=DT.TRAIN_KW)), "curve": [], "best": None, "budgets": {},
           "init_from": {"path": f"models/t602/{name}_ckpt.pt", "sha256": sha, "timesteps": T0[s], "env_kwargs": old["cfg"]["env_kwargs"]}}
    (DIR / f"{name}_ckpt.pt").write_bytes(raw)
    (DIR / f"{name}_log.json").write_text(json.dumps(log, indent=1))


def train_job(s: int) -> dict:
    start_files(s)
    log = B.read_log(DIR, f"place_s{s}")
    if log["sessions"][-1]["t1"] != T0[s]:
        return {"name": f"place_s{s}", "skipped": True}
    return B.run_session("place", s, DIR, snap_dir=SNAP, save_tail=B.TAIL_N, env_kwargs=DT.TRAIN_KW)


def policy(env, run: str, s: int):
    """run＝start（直接移植）／P1…P5／end／best／scripted。"""
    import torch

    from sixaxis.rltrain import SB3Policy

    if run == "scripted":
        from sixaxis.rlplace import ScriptedPlacePolicy

        return ScriptedPlacePolicy(env)
    if run in ("start", "end"):
        ck = torch.load((B.T602_DIR if run == "start" else DIR) / f"place_s{s}_ckpt.pt", weights_only=True)
        if int(ck["num_timesteps"]) != T0[s] + (R if run == "end" else 0):
            raise RuntimeError(f"place_s{s} {run}: checkpoint 是 {ck['num_timesteps']} 步")
        sd = ck["actor"]
    else:
        sd = torch.load(DIR / f"place_s{s}_best.pt" if run == "best" else B.snap_path(SNAP, f"place_s{s}", AT[s][run]), weights_only=True)
    model, _ = B._new_model("place", env, 0, {}, buffer_size=1)
    model.policy.actor.load_state_dict(sd)
    return SB3Policy(model)


GROUPS = ([("val", "start", s) for s in SEEDS] + [("val", p, s) for p in POINTS for s in SEEDS] + [("val", "scripted", 0)]
          + [("test", r, s) for r in ("start", "end", "best") for s in SEEDS] + [("test", "scripted", 0)])


def _file(st: str, run: str, s: int, i: int) -> Path:
    return CACHE / f"ev_{st}_{run}_{s}_{i}.json"


def eval_job(a) -> str:
    st, run, s, i = a
    out = _file(*a)
    if not out.exists():
        import torch

        torch.set_num_threads(1)
        env = B.make_env("place", DT.TRAIN_KW)
        pol = policy(env, run, s)
        rows = [A.run_audit_episode("place", env, pol, sd) for sd in SETS[st][i:i + CHUNK]]
        env.close()
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.rename(out)
    return f"{st} {run} {s} {i}"


def rows_of(st: str, run: str, s: int) -> list[dict]:
    r = [x for i in range(0, 200, CHUNK) for x in json.loads(_file(st, run, s, i).read_text())]
    assert [x["seed"] for x in r] == SETS[st]
    return r


# ---------------------------------------------------------------------- 分析
def succ(rows) -> np.ndarray:
    return np.array([r["success"] for r in rows], float)


def compare(V: dict) -> dict:
    """V[(run, s)]＝200 個驗證情境的成敗（0/1）。後段平均 − 直接移植，以及各時間點。"""
    from sixaxis.stats import cluster_diff_ci

    late = {s: np.mean([V[p, s] for p in LATE], axis=0) for s in SEEDS}
    early = {s: np.mean([V[p, s] for p in ("P1", "P2")], axis=0) for s in SEEDS}
    col = lambda f: np.array([f(s) for s in SEEDS]).T  # noqa: E731
    st = col(lambda s: V["start", s])
    out = {"start": {s: float(V["start", s].mean()) for s in SEEDS}, "points": {p: {s: float(V[p, s].mean()) for s in SEEDS} for p in POINTS}}
    for nm, x in (("late", late), ("early", early)):
        out[nm] = {"mean": {s: float(x[s].mean()) for s in SEEDS}, "pooled": cluster_diff_ci(st, col(lambda s, x=x: x[s])),
                   "chain": {s: cluster_diff_ci(V["start", s][:, None], x[s][:, None]) for s in SEEDS}}
    return out


def decide(cmp_: dict, phys: dict, ratio: dict) -> dict:
    g = cmp_["late"]
    D1 = bool(g["pooled"]["diff"] >= GATE["D1"] and g["pooled"]["lo"] > 0)
    D2 = bool(all(c["diff"] >= GATE["D2"] for c in g["chain"].values()))
    D3 = bool(phys["over"]["rate"] <= GATE["D3"] and phys["sat_frac"] <= GATE["D3"])
    D4 = bool(all(x > 1 for x in ratio["rate_strict"]["per"].values()) and ratio["rate_strict"]["lo"] > 1)
    return {"D1": D1, "D2": D2, "D3": D3, "D4": D4, "continue": D1 and D2 and D3}


def handling_limit(rl: list[dict], ref: list[dict]) -> float:
    """每次失敗另加多少處理時間 X [s]，RL 的有效產能就降到與腳本相同（看到結果後加做的換算，不列入判準）。
    k/(T + n_f X) = R_ref → X = (k/R_ref − T)/n_f；k、T、n_f＝RL 的成功數、總占用時間、失敗數（腳本全部成功）。"""
    from sixaxis.cost import episode_time

    k, T = sum(r["success"] for r in rl), sum(episode_time(r) for r in rl)
    R_ref = sum(r["success"] for r in ref) / sum(episode_time(r) for r in ref)
    return (k / R_ref - T) / (len(rl) - k)


def analyse() -> dict:
    from sixaxis.stats import cluster_diff_ci, paired_diff_ci

    raw = {(st, run, s): rows_of(st, run, s) for st, run, s in GROUPS}
    G = {f"{st}/{run}" + ("" if run == "scripted" else f"_s{s}"): F.group_summary(r) for (st, run, s), r in raw.items()}
    cmp_ = compare({(run, s): succ(r) for (st, run, s), r in raw.items() if st == "val" and run != "scripted"})
    ends = [r for s in SEEDS for r in raw["test", "end", s]]
    phys = {"over": A.rate(sum(r["speed"]["over"] for r in ends), len(ends)), "sat_frac": sum(r["speed"]["sat_steps"] for r in ends) / sum(r["steps"] for r in ends)}
    T = {f"train/{run}_s{s}": raw["test", run, s] for run in ("start", "end", "best") for s in SEEDS} | {"train/scripted": raw["test", "scripted", 0]}
    ratio = {run: F.boot_ratio(T, "train", [f"{run}_s{s}" for s in SEEDS]) for run in ("start", "end", "best")}
    chain = {run: {s: F.boot_ratio(T, "train", [f"{run}_s{s}"])["rate_strict"] for s in SEEDS} for run in ("start", "end", "best")}
    extra = {run: {s: handling_limit(raw["test", run, s], raw["test", "scripted", 0]) for s in SEEDS}
             | {"all": handling_limit([r for s in SEEDS for r in raw["test", run, s]], raw["test", "scripted", 0])} for run in ("start", "end", "best")}
    test = {}
    for run in ("end", "best"):
        x, y = (np.array([succ(raw["test", q, s]) for s in SEEDS]).T for q in ("start", run))
        test[run] = {"pooled": cluster_diff_ci(x, y), "a": float(x.mean()), "b": float(y.mean()),
                     "chain": {s: paired_diff_ci(int((x[:, s] > y[:, s]).sum()), int((x[:, s] < y[:, s]).sum()), 200) for s in SEEDS}}
    b = json.loads((DATA / f"{F.TAG}.json").read_text())
    same = all([r["success"] for r in b["rows"][f"train/t602_ckpt_s{s}"]] == [r["success"] for r in raw["test", "start", s]] for s in SEEDS)
    logs = {s: B.read_log(DIR, f"place_s{s}") for s in SEEDS}
    p = DATA / f"{TAG}.json"
    M = json.loads(p.read_text()) if p.exists() else {}
    import torch

    M |= {"tag": TAG, "numpy": np.__version__, "torch": torch.__version__, "gate": GATE, "at": AT, "t0": T0, "groups": G, "compare": cmp_, "phys": phys, "ratio": ratio, "ratio_chain": chain, "handling": extra, "test": test,
          "base_test": {s: b["groups"][f"base/t602_ckpt_s{s}"]["success"]["rate"] for s in SEEDS}, "start_same_as_f011b": same,
          "decision": decide(cmp_, phys, ratio["end"]),
          "curve": {s: [{k: c[k] for k in ("timesteps", "success_rate", "return_mean")} for c in logs[s]["curve"]] for s in SEEDS},
          "train": {s: {k: logs[s]["sessions"][-1][k] for k in ("k", "t0", "t1", "wall_s", "step_ms", "demo")} | {"best": logs[s]["best"]["timesteps"], "init_from": logs[s]["init_from"]} for s in SEEDS},
          "rows": {f"{st}/{run}_s{s}": [{q: r[q] for q in KEEP} | {"peak": r["speed"]["peak"], "over": r["speed"]["over"], "sat": r["speed"]["sat_steps"]} for r in v]
                   for (st, run, s), v in raw.items()}}
    p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
    return M


def main():
    ap = argparse.ArgumentParser()
    for k in ("train", "eval", "analyse"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.train:
        for r in F.pool(train_job, list(SEEDS), 3):
            print(r)
    if a.eval:
        F.pool(eval_job, [(*g, i) for g in GROUPS for i in range(0, 200, CHUNK)], a.procs)
    if a.analyse:
        M = json.loads(json.dumps(analyse(), default=float))
        for k, g in M["groups"].items():
            print(f"{k:18s} succ {g['success']['rate']:.3f} over {g['over']['k']} sat {g['sat_frac']:.4f} t {g['t_cycle'] or 0:.2f} rate {g['rate_strict']:.0f}")
        for k in ("compare", "phys", "ratio", "ratio_chain", "handling", "test", "decision", "start_same_as_f011b"):
            print(k, json.dumps(M[k]))


if __name__ == "__main__":
    main()
