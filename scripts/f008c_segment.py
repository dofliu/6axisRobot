"""F008c：協定 v3（跨段另存最近 40 000 筆線上轉移）與 v1（清空回放緩衝）的整段比較。

QA 2026-12-23、F008a、F008b 只比較了邊界後 20 000 步。本試驗由同一起點（T602 第六輪結束的 828 000 步）各訓練一整段
（第 6 段，138 000 步，828 000 → 966 000），回答：v3 是否提高整段的成功率，值得每段多存約 1.8 MB？

設計：
* 起點：git `REF` 的 models/t602/rand_s{0,1,2}_{ckpt.pt,best.pt,log.json,tail.xz}（v1 訓練的 828 000 步）。
* 兩組都用 `budget.run_session`、同一續訓種子 σ = s + 600、同一組示範、同樣重設 Adam 動差與目標網路；只差 v3 在示範之後接回
  上一段最近 40 000 筆線上轉移。v3 在獨立目錄 models/f008c/ 訓練；v1 就是 T602 的正式訓練段（models/t602/）。
* 段內 actor 快照（`snap_dir`，只讀、不入庫）在驗證集 7000–7199（200 情境，選協定用，與測試情境 1000–1199、
  學習曲線評估集 5000–5049 不重疊）評估。
* 單次執行的訓練上限約 40 分鐘（4 核＝4 段），故分兩次執行：F008c1 訓練 v3 三條鏈＋v1 rand_s0（填滿第 4 核）；
  F008c2 在 T602 第七輪訓練 v1 rand_s1／s2 後完成比較。

判定（2026-12-26 訓練前訂定；只在兩組 3 條鏈都齊全後判定，F008c1 只報告、不判定）：
* 主要量 A(組, 鏈)＝段內 7 個等距時間點（840 000 … 960 000，每 20 000 步）驗證集成功率的平均。
* W1 整段較高：A(v3) − A(v1) 的 3 鏈平均 ≥ +0.05，且 3 條鏈都 > 0，且以情境為群集的 95 % 區間下界 > 0
  （`stats.cluster_diff_ci`：每情境先對 3 鏈 × 7 時間點取平均差）。
  門檻 0.05 的依據：v1 第 2–5 段的段內評估平均，鏈內標準差合併 0.033 → 3 鏈平均差的標準誤約 0.033·√(2/3) = 0.027，
  0.05 約為 1.9 倍（`null_margin`）；單一時間點的比較受續訓後大幅擺動影響（F008b：同一次執行內可擺動 0.54），不用。
* W3 段末不較差：966 000 步的 v3 − v1，3 鏈合併（600 對）配對差的 95 % 區間（Agresti & Min）下界 ≥ −0.10。
* 建議：W1 且 W3 → 建議 T602 的 randplace 改用 v3（由 Dof 決定）；其餘 → 建議維持 v1，F008 結案。
* 次要量（只描述）：W2 續訓後下降＝840 000、860 000 兩點平均 − 起點（驗證集），兩組比較；評估集的恢復步數；段末的週期與放置誤差。

F008C_CACHE=<暫存目錄> PYTHONPATH=.:scripts python3 scripts/f008c_segment.py --train   # ≈ 45 分鐘（4 核）；已完成的段會跳過
F008C_CACHE=<同上>    PYTHONPATH=.:scripts python3 scripts/f008c_segment.py --eval    # 驗證集評估 → docs/test-reports/data/<TAG>.json
F008c2（v1 由 `t602_train.py --snap-dir $F008C_CACHE/v1` 訓練；快照不入庫，v3 與 v1 rand_s0 的逐情境成敗由 F008c1 的 JSON 併入）：
    ... f008c_segment.py --eval --tag <日期>_F008c2 --pairs v1:rand_s1,v1:rand_s2 --merge 2026-12-26_F008c1
"""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qa_t9_boundary import CHAINS, ROOT, git_file  # noqa: E402

from sixaxis import budget as B  # noqa: E402

TAG = "2026-12-26_F008c1"
DATA = ROOT / "docs" / "test-reports" / "data"
CACHE = Path(os.environ.get("F008C_CACHE", "/tmp/f008c_cache"))
REF = "4d382ec"  # T602 第六輪（828 000 步）
V3_DIR = B.MODELS / "f008c"
T0, T1, SESSION_K = 828_000, 966_000, 6
POINTS = tuple(range(840_000, 960_001, 20_000))  # 主要量的 7 個時間點
DIP = POINTS[:2]
VAL_SEEDS = list(range(7000, 7200))
CHUNK = 50
KEEP = ("seed", "success", "collision", "t_cycle", "acc_mm")
GATE = {"W1_mean": 0.05, "W3_lo": -0.10}
TRAIN = [("v3", c) for c in CHAINS] + [("v1", "rand_s0")]


def group_dir(group: str) -> Path:
    return V3_DIR if group == "v3" else B.T602_DIR


def start_files(chain: str) -> None:
    """把起點複製到 v3 的獨立目錄（已開始訓練則不動）。"""
    V3_DIR.mkdir(parents=True, exist_ok=True)
    if (V3_DIR / f"{chain}_log.json").exists():
        return
    for f in ("ckpt.pt", "best.pt", "tail.xz", "log.json"):  # log 最後寫：中斷後可由此判斷是否複製完整
        (V3_DIR / f"{chain}_{f}").write_bytes(git_file(REF, f"models/t602/{chain}_{f}"))


def train_job(job: tuple[str, str]) -> dict:
    group, chain = job
    if group == "v3":
        start_files(chain)
    n = len(B.read_log(group_dir(group), chain)["sessions"])
    if n > SESSION_K:
        return {"group": group, "name": chain, "skipped": True}
    if n < SESSION_K:
        raise RuntimeError(f"{chain}: 已完成 {n} 段，起點應為 {SESSION_K} 段")
    c = B.Chain.parse(chain)
    kw = {"carry": "tail", "save_tail": B.TAIL_N} if group == "v3" else {}
    return {"group": group, **B.run_session(c.task, c.seed, group_dir(group), snap_dir=CACHE / group, **kw)}


def actor_state(run: str, chain: str) -> dict:
    """run ＝ "start" 或 "<組>_<步數>"。"""
    import io

    import torch

    if run == "start":
        return torch.load(io.BytesIO(git_file(REF, f"models/t602/{chain}_ckpt.pt")), weights_only=True)["actor"]
    g, t = run.split("_")
    p = B.snap_path(CACHE / g, chain, int(t))
    if not p.exists() and int(t) == T1:  # 段末策略也在入庫的 checkpoint（下一段會覆寫，故核對步數）
        ck = torch.load(group_dir(g) / f"{chain}_ckpt.pt", weights_only=True)
        if int(ck["num_timesteps"]) != T1:
            raise RuntimeError(f"{g} {chain}：checkpoint 已是 {ck['num_timesteps']} 步，不是 {T1}")
        return ck["actor"]
    return torch.load(p, weights_only=True)


def eval_job(args: tuple[str, str, int]) -> tuple:
    chain, run, i = args
    out = CACHE / f"val_{chain}_{run}_{i}.json"
    if not out.exists():
        import torch

        torch.set_num_threads(1)
        rows = B.eval_actor(actor_state(run, chain), "randplace", VAL_SEEDS[i:i + CHUNK])
        out.write_text(json.dumps([{k: r[k] for k in KEEP} for r in rows]))
    return chain, run, json.loads(out.read_text())


def record(x: list[dict]) -> dict:
    """一個策略在 200 個驗證情境的彙總（succ＝依情境順序的成敗字串）。"""
    from sixaxis.stats import wilson

    x = sorted(x, key=lambda e: e["seed"])
    assert [e["seed"] for e in x] == VAL_SEEDS
    ok = [e for e in x if e["success"]]
    return {"succ": "".join("01"[bool(e["success"])] for e in x), "rate": len(ok) / 200, "wilson": wilson(len(ok), 200),
            "collisions": sum(bool(e["collision"]) for e in x),
            "t_cycle": float(np.mean([e["t_cycle"] for e in ok])) if ok else None,
            "acc_mm": float(np.mean([e["acc_mm"] for e in ok])) if ok else None}


def evaluate(pairs: list[tuple[str, str]], n: int = 4) -> dict:
    """pairs ＝ [(組, 鏈)]；回傳 {組或 "start": {鏈: {步數: 紀錄}}}。"""
    jobs = [(c, "start", i) for c in dict.fromkeys(c for _, c in pairs) for i in range(0, 200, CHUNK)]
    jobs += [(c, f"{g}_{t}", i) for t in (*POINTS, T1) for g, c in pairs for i in range(0, 200, CHUNK)]
    rows: dict = {}
    with get_context("spawn").Pool(n) as pool:
        for c, r, x in pool.imap_unordered(eval_job, jobs, chunksize=1):
            rows.setdefault((c, r), []).extend(x)
    out: dict = {}
    for (c, r), x in sorted(rows.items()):
        g, t = ("start", str(T0)) if r == "start" else r.split("_")
        out.setdefault(g, {}).setdefault(c, {})[t] = record(x)
    return out


def matrix(val: dict, group: str, chain: str, points=POINTS) -> np.ndarray:
    """(200 情境, 時間點) 的成敗矩陣。"""
    return np.array([[ch == "1" for ch in val[group][chain][str(t)]["succ"]] for t in points], float).T


def null_margin(logs: dict[str, dict], ks=(2, 3, 4, 5)) -> dict:
    """v1 各段段內評估（50 回合）平均的鏈內變異 → 3 鏈平均差的標準誤（兩組各 1 次執行）。"""
    m = {c: [float(np.mean([e["success_rate"] for e in L["curve"] if e["session"] == k])) for k in ks]
         for c, L in logs.items()}
    sd = float(np.sqrt(np.mean([np.var(v, ddof=1) for v in m.values()])))
    return {"segment_means": m, "sd_within": sd, "se_diff": sd * float(np.sqrt(2 / len(m)))}


def segment_curve(log: dict, t0: int = T0, k: int = SESSION_K) -> dict:
    """第 k 段（預設第 6 段）的評估集曲線、續訓前水準、下降與恢復步數（`budget.boundary_effects`）。"""
    b = B.boundary_effects(log["curve"], [s["t0"] for s in log["sessions"][1:]])
    e = next(x for x in b["boundaries"] if x["t0"] == t0)
    cv = [c for c in log["curve"] if c["session"] == k]
    keep = ("timesteps", "success_rate", "return_mean")
    s = log["sessions"][k]
    return {"boundary": {x: e[x] for x in ("before", "after", "d", "pct", "recover_dt")},
            "mean": float(np.mean([c["success_rate"] for c in cv])), "curve": [{x: c[x] for x in keep} for c in cv],
            "session": {x: s.get(x) for x in ("k", "sigma", "t0", "t1", "wall_s", "step_ms", "protocol", "carry", "tail_saved",
                                              "numpy", "torch", "sb3", "cpu", "started_utc", "ent_coef")}}


def compare(val: dict, chains=CHAINS, points=POINTS, dip=DIP, start=T0, end=T1) -> dict:
    """段內平均 A、對起點的下降、與（兩組都有的鏈）v3 − v1 的配對比較。
    points／dip／start／end＝時間點的鍵（F008c 為步數；F009 各鏈起點不同，用相對位置）。"""
    from sixaxis.compare import mcnemar_exact
    from sixaxis.stats import cluster_diff_ci, paired_diff_ci, seed_summary

    groups = [g for g in ("v3", "v1") if g in val]
    out: dict = {"A": {g: {c: float(matrix(val, g, c, points).mean()) for c in val[g]} for g in groups}, "dip": {}}
    for g in groups:
        S = {c: np.repeat(matrix(val, "start", c, (start,)), len(dip), axis=1) for c in val[g]}
        D = {c: matrix(val, g, c, dip) for c in val[g]}
        out["dip"][g] = {"per_chain": {c: cluster_diff_ci(S[c], D[c]) for c in D},
                         "pooled": cluster_diff_ci(np.hstack(list(S.values())), np.hstack(list(D.values())))}
    both = [c for c in chains if all(c in val.get(g, {}) for g in ("v3", "v1"))]
    out["chains_both"] = both
    if both:
        X = {g: [matrix(val, g, c, points) for c in both] for g in ("v1", "v3")}
        E = {g: [matrix(val, g, c, (end,))[:, 0] > 0.5 for c in both] for g in ("v1", "v3")}
        m = mcnemar_exact(np.concatenate(E["v1"]), np.concatenate(E["v3"]))
        out["segment"] = {
            "per_chain": {c: cluster_diff_ci(a, b) for c, a, b in zip(both, X["v1"], X["v3"], strict=True)},
            "pooled": cluster_diff_ci(np.hstack(X["v1"]), np.hstack(X["v3"])),
            "seed_diff": seed_summary([out["A"]["v3"][c] - out["A"]["v1"][c] for c in both])}
        out["end"] = {"per_chain": {c: float(b.mean() - a.mean()) for c, a, b in zip(both, E["v1"], E["v3"], strict=True)},
                      "pooled": {**m, **paired_diff_ci(m["n10"], m["n01"], 200 * len(both))}}
    return out


def decide(C: dict, chains=CHAINS, gate=GATE) -> dict:
    """事先訂定的判定（檔頭）；兩組的 3 條鏈未齊全時只回傳 pending。"""
    if len(C["chains_both"]) < len(chains):
        return {"pending": True, "missing_v1": [c for c in chains if c not in C["chains_both"]]}
    s, eps = C["segment"], 1e-9
    w1 = {"mean": s["seed_diff"]["mean"] >= gate["W1_mean"] - eps,
          "all_chains": all(v["diff"] > 0 for v in s["per_chain"].values()), "ci": s["pooled"]["lo"] > 0}
    w3 = C["end"]["pooled"]["lo"] >= gate["W3_lo"] - eps
    return {"pending": False, "W1": all(w1.values()), "W1_parts": w1, "W3": bool(w3),
            "recommend": "v3" if all(w1.values()) and w3 else "v1"}


def merge(val: dict, train: dict, base: dict) -> dict:
    """併入先前執行的逐情境成敗與訓練段；重複者（起點策略的重評）須逐情境相同，否則兩次執行不可配對。"""
    for g, x in base["val"].items():
        for c, r in x.items():
            for t, e in r.items():
                have = val.setdefault(g, {}).setdefault(c, {}).setdefault(t, e)
                if have["succ"] != e["succ"]:
                    raise RuntimeError(f"{g} {c} {t}：與 {base['tag']} 的逐情境成敗不同")
    for g, x in base["train"].items():
        for c, r in x.items():
            train.setdefault(g, {}).setdefault(c, r)
    return {"tag": base["tag"], "versions": base["versions"]}


def summary(val: dict, pairs: list[tuple[str, str]], tag: str = TAG, base: dict | None = None) -> dict:
    import stable_baselines3
    import torch

    train = {g: {c: segment_curve(B.read_log(group_dir(g), c)) for g_, c in pairs if g_ == g} for g in ("v3", "v1")}
    merged = merge(val, train, base) if base else None
    val, train = ({g: dict(sorted(x.items())) for g, x in d.items()} for d in (val, train))  # 併入後依鏈名排序
    logs = {c: json.loads(git_file(REF, f"models/t602/{c}_log.json")) for c in CHAINS}
    C = compare(val)
    return {"tag": tag, "merged": merged, "ref": REF, "t0": T0, "t1": T1, "points": list(POINTS), "gate": GATE,
            "val_seeds": [VAL_SEEDS[0], VAL_SEEDS[-1]], "pairs": [list(p) for p in pairs],
            "versions": {"numpy": np.__version__, "torch": torch.__version__, "sb3": stable_baselines3.__version__,
                         "python": sys.version.split()[0], "cpu": B.cpu_name()},
            "null": null_margin(logs), "val": val, "compare": C, "decision": decide(C), "train": train,
            "remaining_rand": len(CHAINS) * (len(B.session_bounds(B.config("randplace"))) - SESSION_K - 1)}


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    if "--train" in sys.argv:
        t = time.perf_counter()
        with get_context("spawn").Pool(4) as pool:
            for r in pool.imap_unordered(train_job, TRAIN, chunksize=1):
                print("==", r, flush=True)
        print(f"訓練 wall {time.perf_counter() - t:.0f} s")
    if "--eval" in sys.argv:
        def arg(k: str, d: str | None = None) -> str | None:
            return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d

        t, tag = time.perf_counter(), arg("--tag", TAG)
        pairs = [tuple(p.split(":")) for p in arg("--pairs").split(",")] if "--pairs" in sys.argv else TRAIN
        base = json.loads((DATA / f"{arg('--merge')}.json").read_text()) if "--merge" in sys.argv else None
        cached = len(list(CACHE.glob("val_*.json")))  # 事先評估好的區塊數（> 0 時 eval_wall_s 不是整批評估的時間）
        M = summary(evaluate(pairs), pairs, tag, base)
        M["eval_wall_s"], M["eval_cached"] = time.perf_counter() - t, cached
        (DATA / f"{tag}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False))
        for g, x in M["val"].items():
            for c, r in x.items():
                print(g, c, {k: v["rate"] for k, v in r.items()})
        print(json.dumps({k: M["compare"][k] for k in M["compare"]}, indent=1), M["decision"], M["eval_wall_s"])


if __name__ == "__main__":
    main()
