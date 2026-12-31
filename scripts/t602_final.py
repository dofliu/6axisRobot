"""T602 收尾：RL 運算預算縮放的最終結論（不再訓練，只評估既有存檔）。

設計（評估前提交；看到結果後不修改，另外加做的分析在報告中標明）
------------------------------------------------------------------
**存檔**（全部是舊環境訓練的 T602 鏈；place、randplace × 種子 0–2）
  end    每一段結束時的 checkpoint（由 git 歷史取回，步數與核·時讀自當時的檔案與紀錄）。每點離段起點都是整段的長度，
         避開先前縮放曲線「各預算點在段內位置不同」的問題 → 縮放與外推的主要資料
  last   place 的 1×（158 000 步）與 2×（316 000 步）快照。randplace 的 1×／2×／4× 就是段末，不重複
  best   以固定評估集（種子 5000–5049）挑選的 best≤1×／2×／4×／目前
  v3     F008c／F009 以協定 v3（跨段保留 40 000 筆轉移）另外訓練的一段的段末，與同步數的 v1 比較
**環境**
  base   訓練時的環境（T207、T602 各輪報告用的環境；沒有轉子慣量、手指不限速）
  train  `drivetrain.TRAIN_KW`（F011b：轉子慣量、手指 0.15 m/s、關節速度指令的加速度限制），策略直接移植，不重新訓練
**情境**：T207 的 200 個測試情境（1000–1199），`speedaudit.run_audit_episode`。腳本基準在兩個環境都重跑。
**嚴格判定**：任一 2 ms 子步關節速度 > 180 deg/s 即視為失敗（F010）。

判準
  S1 縮放：段末存檔的同情境配對差（三條鏈平均，以情境為群集的 95 % 區間）
       place      112 000 → 224 000、224 000 → 448 000 步
       randplace  138 000 → 276 000、276 000 → 552 000、276 000 → 966 000 步
     讀法（`scaling.verdict`）：區間不含 0 ＝上升／下降；含 0 且整個在 ±0.05 內 ＝持平；其餘 ＝無法判定。
     「加大預算有改善」另外要求三條鏈同方向。1× 以後的比較是否改善，看 224 000 → 448 000 與 276 000 → 966 000。
  S2 外推到 99 %：四種曲線（`sixaxis/scaling.py`）擬合 end 點。只有 E1（AICc 最佳曲線的漸近值達到 99 %）、
     E2（同一種曲線用前半段預算預測後半段，平均誤差 ≤ 0.05）、E3（重抽區間上界有限）都成立才引用所需預算，
     否則結論是「現有資料不支持外推」，冪律（最樂觀的曲線）的數值只當參考下限列出。
     前半段：place ≤ 224 000 步、randplace ≤ 552 000 步。主要看 base 的原判定；train 與嚴格判定列為補充。
  S3 T207 的結論在哪個預算點改變：每個 end／best 存檔對同環境的腳本
       J1 成功率較低（McNemar p < 0.05）  JA 放置誤差較大（兩者皆成功的情境，配對 t 與 Wilcoxon 都 p < 0.05）
       J3 成功時週期較短（同上）          J4 有效產能較高（T207c 公式；嚴格判定；三鏈平均比值的情境重抽區間下界 > 1）
     「改變」＝同一預算點的三條鏈都不再符合 T207 的說法（J1、JA：傳統較好；J3、J4：RL 較好）。
  S4 協定 v3 是否改變結論：v3 − v1 的段末配對差（同 S1 讀法），以及 v3 的 J1。

評估前已經看過的資料：T602 各輪報告的 base 測試成功率（place 1×、2×、224 000、336 000 步與兩條鏈的 448 000 步；
randplace 1×、2×、828 000、966 000 步與一條鏈的 4×），F011b 的 place 1×、2×、目前存檔（兩個環境），F009／F008c 的驗證集比較。
沒有看過的：randplace 在 train 環境的任何結果、138 000／414 000／690 000 步的測試結果、各預算點的超速比例、v3 存檔的測試結果、
全部的曲線擬合。

看到部分結果後的更正與加做（判準 S1–S4 不變）
  上面「randplace 的 1×／2×／4× 就是段末，不重複」不正確：預算點快照在評估回呼中存檔，段末 checkpoint 又多了最後一次梯度更新
  （`budget.run_session`），步數相同但權重不同。因此補評 randplace 的 7 個 last 快照（與先前報告核對），
  並以「快照 vs 同步數的段末」量測只差一次梯度更新時，200 情境成功率會差多少（`one_step`）。
  S1 的「下降」只有情境抽樣的區間，沒有計入同一條鏈各存檔之間的起伏 → 加算 1× 以後段末存檔的逐鏈標準差（`wobble`）。

PYTHONPATH=. python3 scripts/t602_final.py --ckpt        # 由 git 歷史取回段末 checkpoint（淺層 clone 先 git fetch --unshallow）
PYTHONPATH=. python3 scripts/t602_final.py --eval        # 4 行程，逐組快取，可續跑
PYTHONPATH=. python3 scripts/t602_final.py --analyse     # → docs/test-reports/data/<TAG>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sixaxis import budget as B  # noqa: E402
from sixaxis import compare as C  # noqa: E402
from sixaxis import drivetrain as DT  # noqa: E402
from sixaxis import scaling as S  # noqa: E402
from sixaxis import speedaudit as A  # noqa: E402

TAG = "2027-01-01_T602"
DATA = ROOT / "docs" / "test-reports" / "data"
CACHE = Path(os.environ.get("T602F_CACHE", ROOT / "data" / "t602_final"))
CK = CACHE / "ckpt"
SEEDS, CHUNK = (0, 1, 2), 25
ENVS = {"base": {}, "train": DT.TRAIN_KW}
SHORT = {t: v["short"] for t, v in B.TASKS.items()}
V3 = {"place": ROOT / "models" / "f009", "randplace": ROOT / "models" / "f008c"}
STEPS = {"place": [((112_000, 224_000), "early"), ((224_000, 448_000), "main")],
         "randplace": [((138_000, 276_000), "early"), ((276_000, 552_000), "double"), ((276_000, 966_000), "main")]}
SPLIT = {"place": 224_000, "randplace": 552_000}
P_TARGET, MARGIN = 0.99, 0.05


# ---------------------------------------------------------------------- 存檔
def _git(*a) -> bytes:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, check=True).stdout


def fetch_ckpts() -> dict:
    """git 歷史中每一段結束時的 checkpoint（只留 actor）→ data/t602_final/ckpt/，索引記步數、核·時、commit。"""
    import io

    import torch

    CK.mkdir(parents=True, exist_ok=True)
    idx = {}
    for c in B.CHAINS:
        rel = f"models/t602/{c.name}"
        for rev in _git("log", "--format=%H", "origin/main", "--", f"{rel}_ckpt.pt").decode().split():
            ck = torch.load(io.BytesIO(_git("show", f"{rev}:{rel}_ckpt.pt")), weights_only=True)
            t = int(ck["num_timesteps"])
            log = json.loads(_git("show", f"{rev}:{rel}_log.json"))
            if int(log["sessions"][-1]["t1"]) != t:
                raise RuntimeError(f"{c.name}：{rev[:10]} 的 checkpoint 與紀錄步數不同")
            p = CK / f"{c.name}_{t}.pt"
            torch.save(ck["actor"], p)
            idx[f"{c.name}@{t}"] = {"rev": rev[:10], "core_h": sum(s["wall_s"] for s in log["sessions"]) / 3600}
    (CK / "index.json").write_text(json.dumps(idx, indent=1))
    return idx


def index() -> dict:
    return json.loads((CK / "index.json").read_text())


def policies() -> dict[str, dict]:
    """要評估的存檔：key → {task, chain, set, t（選到的步數）, B（預算步數）, core_h, path}。"""
    out = {}
    for k, v in index().items():
        n, t = k.split("@")
        out[f"end/{n}@{t}"] = {"chain": n, "t": int(t), "B": int(t), "core_h": v["core_h"], "path": CK / f"{n}_{t}.pt"}
    for c in B.CHAINS:
        log = B.read_log(B.T602_DIR, c.name)
        now = log["sessions"][-1]["t1"]
        for m, b in log["budgets"].items():
            x = {"chain": c.name, "B": b["timesteps"], "core_h": b["core_h"]}
            out[f"last/{c.name}@{m}x"] = {**x, "t": b["timesteps"], "path": B.snapshot_path(B.T602_DIR, c.name, int(m), "last")}
            out[f"best/{c.name}@{m}x"] = {**x, "t": b["best"]["timesteps"], "path": B.snapshot_path(B.T602_DIR, c.name, int(m), "best")}
        out[f"best/{c.name}@now"] = {"chain": c.name, "B": now, "t": log["best"]["timesteps"], "path": B.T602_DIR / f"{c.name}_best.pt",
                                     "core_h": sum(s["wall_s"] for s in log["sessions"]) / 3600}
        v = json.loads((V3[c.task] / f"{c.name}_log.json").read_text())["sessions"]
        out[f"v3/{c.name}@{v[-1]['t1']}"] = {"chain": c.name, "B": v[-1]["t1"], "t": v[-1]["t1"], "path": V3[c.task] / f"{c.name}_ckpt.pt",
                                             "core_h": sum(s["wall_s"] for s in v) / 3600}
    for k, v in out.items():
        v["task"] = B.Chain.parse(v["chain"]).task
        v["set"] = k.split("/")[0]
    return out


def actor_of(path: Path) -> dict:
    import torch

    d = torch.load(path, weights_only=True)
    return d["actor"] if "actor" in d else d


def digest(actor: dict) -> str:
    """actor 權重的 SHA-256（與存檔格式無關）；同一組權重只評估一次。"""
    h = hashlib.sha256()
    for k in sorted(actor):
        h.update(k.encode() + actor[k].numpy().tobytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------- 評估
def _file(env: str, task: str, pid: str, i: int) -> Path:
    return CACHE / f"ev_{env}_{SHORT[task]}_{pid}_{i}.json"


def eval_job(a) -> str:
    env_name, task, pid, path, i = a
    out = _file(env_name, task, pid, i)
    if not out.exists():
        import torch

        torch.set_num_threads(1)
        env = B.make_env(task, {**B.TEST_ENV[task], **ENVS[env_name]})
        if pid == "scripted":
            if task == "place":
                from sixaxis.rlplace import ScriptedPlacePolicy as P
            else:
                from sixaxis.rlrand import ScriptedRandPlacePolicy as P
            pol = P(env)
        else:
            from sixaxis.rltrain import SB3Policy

            model, _ = B._new_model(task, env, 0, {}, buffer_size=1)
            model.policy.actor.load_state_dict(actor_of(Path(path)))
            pol = SB3Policy(model)
        rows = [A.run_audit_episode(task, env, pol, s) for s in C.SEEDS[i:i + CHUNK]]
        env.close()
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.rename(out)
    return f"{env_name} {task} {pid} {i}"


def jobs() -> list[tuple]:
    """腳本、段末、快照、best、v3 的順序；相同權重只排一次。"""
    P, seen, out = policies(), set(), []
    order = {"end": 0, "last": 1, "best": 2, "v3": 3}
    for env in ENVS:
        for task in B.TASKS:
            out += [(env, task, "scripted", "", i) for i in range(0, 200, CHUNK)]
    for k in sorted(P, key=lambda k: (order[P[k]["set"]], k)):
        pid = digest(actor_of(P[k]["path"]))
        if (P[k]["task"], pid) not in seen:
            seen.add((P[k]["task"], pid))
            out += [(e, P[k]["task"], pid, str(P[k]["path"]), i) for e in ENVS for i in range(0, 200, CHUNK)]
    return out


def pool(fn, js, procs: int) -> None:
    t0 = time.time()
    with get_context("spawn").Pool(procs) as p:
        for k, r in enumerate(p.imap_unordered(fn, js)):
            if k % 40 == 0 or k == len(js) - 1:
                print(f"{time.time() - t0:7.1f}s {k + 1}/{len(js)} {r}", flush=True)


def rows_of(env: str, task: str, pid: str) -> list[dict]:
    r = [x for i in range(0, 200, CHUNK) for x in json.loads(_file(env, task, pid, i).read_text())]
    assert [x["seed"] for x in r] == C.SEEDS
    return r


# ---------------------------------------------------------------------- 分析
def end_keys(P: dict, task: str) -> list[str]:
    """該任務全部的段末存檔，依步數、鏈排序。"""
    return sorted((k for k, v in P.items() if v["set"] == "end" and v["task"] == task), key=lambda k: (P[k]["t"], k))


def succ(rows, strict: bool = False) -> np.ndarray:
    return np.array([r["success"] for r in (A.strict(rows) if strict else rows)], float)


def vs_script(ref: list[dict], rows: list[dict]) -> dict:
    """單一存檔對同環境腳本的 J1、JA、J3（原判定）與產能比、失敗處理時間上限（嚴格判定）。"""
    from sixaxis.cost import effective_throughput, episode_time

    p, q = C.paired_stats(ref, rows), {}
    sig = lambda x: bool(max(x["p_t"], x["p_wilcoxon"]) < 0.05)  # noqa: E731  NaN → False
    q["J1"] = bool(p["mcnemar"]["p"] < 0.05 and p["mcnemar"]["n10"] > p["mcnemar"]["n01"])
    q["JA"] = bool(p["acc_mm"]["n"] >= 20 and p["acc_mm"]["diff_mean"] > 0 and sig(p["acc_mm"]))
    q["J3"] = bool(p["t_cycle"]["n"] >= 20 and p["t_cycle"]["diff_mean"] < 0 and sig(p["t_cycle"]))
    s, r = A.strict(rows), A.strict(ref)
    k, T = sum(x["success"] for x in s), sum(episode_time(x) for x in s)
    rr = effective_throughput(r) / 3600
    return {**q, "p": p["mcnemar"]["p"], "n_both": p["n_both"], "acc_ratio": p["acc_mm"]["ratio_of_means"],
            "t_ratio": p["t_cycle"]["ratio_of_means"], "E_ratio": p["E_cycle"]["ratio_of_means"],
            "thr": effective_throughput(rows) / effective_throughput(ref), "thr_strict": effective_throughput(s) / (3600 * rr),
            "handling_s": None if k == len(s) or rr == 0 else (k / rr - T) / (len(s) - k)}


def boot_thr(ref: list[dict], many: list[list[dict]], n: int = 10_000, seed: int = 0) -> dict:
    """多條鏈平均的有效產能比（嚴格判定）與以情境重抽的 95 % 區間。"""
    from sixaxis.cost import episode_time

    I = np.random.default_rng(seed).integers(0, 200, (n, 200))
    s0, t0 = succ(ref, True), np.array([episode_time(r) for r in A.strict(ref)])
    x = [(succ(r, True), np.array([episode_time(q) for q in A.strict(r)])) for r in many]
    f = lambda s, t, i: s[i].sum(-1) / t[i].sum(-1)  # noqa: E731
    a = np.arange(200)
    b = np.mean([f(s, t, I) for s, t in x], axis=0) / f(s0, t0, I)
    return {"ratio": float(np.mean([f(s, t, a) for s, t in x]) / f(s0, t0, a)), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}


def contrast(X: np.ndarray, Y: np.ndarray) -> dict:
    """X、Y：(鏈, 情境) 的成敗。三鏈平均差（情境群集區間）、逐鏈差、種子間 t 區間與讀法。"""
    from sixaxis.stats import cluster_diff_ci, seed_summary

    d = cluster_diff_ci(X.T, Y.T)
    per = (Y.mean(1) - X.mean(1)).tolist()
    return d | {"a": float(X.mean()), "b": float(Y.mean()), "chain": per, "seed_ci": seed_summary(per)["ci"],
                "verdict": S.verdict(d, MARGIN), "same_sign": bool(all(v > 0 for v in per) or all(v < 0 for v in per))}


def analyse() -> dict:
    P = policies()
    for v in P.values():
        v["pid"] = digest(actor_of(v["path"]))
    R = {(e, k): rows_of(e, v["task"], v["pid"]) for e in ENVS for k, v in P.items()}
    ref = {(e, t): rows_of(e, t, "scripted") for e in ENVS for t in B.TASKS}
    G = {}
    for (e, k), rows in R.items():
        s, sp, v = C.summarize(rows), A.summarize_speed(rows), P[k]
        G[f"{e}/{k}"] = {"success": A.rate(s["k"], s["n"]), "strict": sp["strict"], "over": sp["over"], "peak_median": sp["peak_median"],
                         "t_cycle": s["t_cycle_mean"], "acc_mm": s["acc_mm_mean"], "E_cycle": s["E_cycle_mean"], "tau_max": s["tau_max_mean"],
                         "sat_frac": sum(r["speed"]["sat_steps"] for r in rows) / sum(r["steps"] for r in rows)} | vs_script(ref[e, v["task"]], rows)
    for (e, t), rows in ref.items():
        s, sp = C.summarize(rows), A.summarize_speed(rows)
        G[f"{e}/scripted/{t}"] = {"success": A.rate(s["k"], s["n"]), "strict": sp["strict"], "over": sp["over"], "t_cycle": s["t_cycle_mean"],
                                  "acc_mm": s["acc_mm_mean"], "E_cycle": s["E_cycle_mean"], "tau_max": s["tau_max_mean"]}
    S1, S2, S3, S4 = {}, {}, {}, {}
    for task in B.TASKS:
        names = [c.name for c in B.CHAINS if c.task == task]
        B1 = B.TASKS[task]["B1"]
        for e in ENVS:
            for st in (False, True):
                key = f"{e}/{'strict' if st else 'raw'}"
                X = lambda k, e=e, st=st: succ(R[e, k], st)  # noqa: E731
                S1.setdefault(task, {})[key] = [
                    {"t0": a, "t1": b, "role": role} | contrast(np.array([X(f"end/{n}@{a}") for n in names]), np.array([X(f"end/{n}@{b}") for n in names]))
                    for (a, b), role in STEPS[task]]
                ks = end_keys(P, task)
                pts = S.Points([P[k]["chain"] for k in ks], [P[k]["t"] / B1 for k in ks], [X(k) for k in ks])
                fit, hind = S.analyse(pts, P_TARGET), S.hindcast(pts, SPLIT[task] / B1)
                S2.setdefault(task, {})[key] = {"fit": fit, "hindcast": hind, "rule": S.can_extrapolate(fit, hind, MARGIN),
                                                "mean": pts.group_mean()}
            # S3：同一預算點三條鏈齊全的 end／best
            cells = {}
            for k, v in P.items():
                if v["task"] == task and v["set"] in ("end", "best"):
                    lab = k.split("@")[1]
                    cells.setdefault((v["set"], lab), []).append(k)
            for (st_, lab), ks in cells.items():
                g = [G[f"{e}/{k}"] for k in ks]
                S3.setdefault(task, {}).setdefault(e, {})[f"{st_}@{lab}"] = {
                    "n_chain": len(ks), "m": float(np.mean([P[k]["B"] for k in ks]) / B1), "core_h": float(np.mean([P[k]["core_h"] for k in ks])),
                    **{j: sum(x[j] for x in g) for j in ("J1", "JA", "J3")}, "thr": boot_thr(ref[e, task], [R[e, k] for k in ks]),
                    "thr_chain": [x["thr_strict"] for x in g], "handling_s": [x["handling_s"] for x in g],
                    "success": float(np.mean([x["success"]["rate"] for x in g])), "strict": float(np.mean([x["strict"]["rate"] for x in g])),
                    "over": float(np.mean([x["over"]["rate"] for x in g])), "acc_ratio": float(np.mean([x["acc_ratio"] for x in g])),
                    "t_ratio": float(np.mean([x["t_ratio"] for x in g])), "E_ratio": float(np.mean([x["E_ratio"] for x in g]))}
            v3 = {n: next(k for k, v in P.items() if v["set"] == "v3" and v["chain"] == n) for n in names}
            v1 = {n: f"end/{n}@{P[k]['t']}" for n, k in v3.items()}
            S4.setdefault(task, {})[e] = contrast(np.array([succ(R[e, v1[n]]) for n in names]), np.array([succ(R[e, v3[n]]) for n in names])) | {
                "J1": sum(G[f"{e}/{k}"]["J1"] for k in v3.values()), "t": {n: P[k]["t"] for n, k in v3.items()}}
    M = {"tag": TAG, "numpy": np.__version__, "p_target": P_TARGET, "margin": MARGIN, "split": SPLIT,
         "B1": {t: B.TASKS[t]["B1"] for t in B.TASKS}, "R": {t: B.TASKS[t]["R"] for t in B.TASKS},
         "policies": {k: {q: v[q] for q in ("task", "chain", "set", "t", "B", "core_h", "pid")} for k, v in P.items()},
         "revs": {k: v["rev"] for k, v in index().items()}, "groups": G, "S1": S1, "S2": S2, "S3": S3, "S4": S4,
         "wobble": wobble(P, R), "one_step": one_step(P, R), "prior": prior_check(P, R), "succ": {f"{e}/{k}": "".join("1" if r["success"] else "0" for r in v) for (e, k), v in R.items()},
         "over": {f"{e}/{k}": "".join("1" if r["speed"]["over"] else "0" for r in v) for (e, k), v in R.items()}}
    p = DATA / f"{TAG}.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    M = clean({k: v for k, v in old.items() if k not in M} | M)
    p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":"), default=float))
    return M


def wobble(P: dict, R: dict) -> dict:
    """1× 以後的段末存檔：同一條鏈內成功率的合併標準差、只有情境抽樣時的標準差 √(p(1−p)/n)、相鄰兩段的最大變化（加做）。"""
    out = {}
    for task in B.TASKS:
        for e in ENVS:
            ch: dict[str, list] = {}
            for k in end_keys(P, task):
                if P[k]["t"] >= B.TASKS[task]["B1"]:
                    ch.setdefault(P[k]["chain"], []).append(float(succ(R[e, k]).mean()))
            x = [v for c in ch.values() for v in c]
            dev = [v - np.mean(c) for c in ch.values() for v in c]
            out[f"{task}/{e}"] = {"sd": float(np.sqrt(np.sum(np.square(dev)) / (len(x) - len(ch)))), "sd_sampling": float(np.sqrt(np.mean([v * (1 - v) / 200 for v in x]))),
                                  "max_step": float(max(abs(b - a) for c in ch.values() for a, b in zip(c, c[1:]))), "n": len(x), "mean": float(np.mean(x))}
    return out


def one_step(P: dict, R: dict) -> list[dict]:
    """同一條鏈、同一步數的預算點快照與段末 checkpoint：只差最後一次梯度更新（加做）。"""
    out = []
    for k, v in P.items():
        q = f"end/{v['chain']}@{v['t']}"
        if v["set"] == "last" and q in P:
            a, b = actor_of(v["path"]), actor_of(P[q]["path"])
            for e in ENVS:
                x, y = succ(R[e, k]), succ(R[e, q])
                out.append({"env": e, "chain": v["chain"], "t": v["t"], "snap": float(x.mean()), "end": float(y.mean()), "diff": float(y.mean() - x.mean()),
                            "changed": int((x != y).sum()), "dw_max": max(float((a[p] - b[p]).abs().max()) for p in a)})
    return out


def clean(x):
    """JSON 沒有 ∞ 與 NaN：非有限值一律存成 null（所需預算 null＝達不到；漸近值 null＝失敗率不下降）。"""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return None if isinstance(x, (float, np.floating)) and not np.isfinite(x) else x


def prior_check(P: dict, R: dict) -> dict:
    """與先前報告的逐情境成敗比對：T602 各輪（base）、F011b（base 與 train 的 place）。"""
    out = {"same": 0, "n": 0, "items": {}}

    def add(name, a, b):
        same = sum(x == y for x, y in zip(a, b, strict=True))
        out["items"][name] = [same, len(a)]
        out["same"], out["n"] = out["same"] + same, out["n"] + len(a)

    s = lambda e, k: "".join("1" if r["success"] else "0" for r in R[e, k])  # noqa: E731
    for f in ("2026-12-25_T602_r6", "2026-12-27_T602_r8"):
        E = json.loads((DATA / f"{f}.json").read_text())["budget_eval"]
        for g in E["seg_end"].values():
            for n, c in g["chains"].items():
                add(f"{f}/{n}@{g['t']}", c["succ"], s("base", f"end/{n}@{g['t']}"))
        if f.endswith("r8"):
            for T in E["tasks"].values():
                for m, pt in T["points"].items():
                    for n, c in pt["chains"].items():
                        add(f"{f}/{n}_b{m}_last", c["last"]["succ"], s("base", f"last/{n}@{m}x"))
                        add(f"{f}/{n}_b{m}_best", c["best"]["succ"], s("base", f"best/{n}@{m}x"))
    F = json.loads((DATA / "2026-12-31_F011b.json").read_text())["rows"]
    for e in ENVS:
        for i, t in enumerate((560_000, 560_000, 448_000)):
            add(f"F011b/{e}/place_s{i}@{t}", "".join("1" if r["success"] else "0" for r in F[f"{e}/t602_ckpt_s{i}"]), s(e, f"end/place_s{i}@{t}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("ckpt", "eval", "analyse"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.ckpt:
        for k, v in sorted(fetch_ckpts().items()):
            print(k, v["rev"], f"{v['core_h']:.2f}")
    if a.eval:
        js = jobs()
        todo = [j for j in js if not _file(*j[:3], j[4]).exists()]
        print(f"{len({(j[1], j[2]) for j in js})} 組策略 × {len(ENVS)} 環境；待跑 {len(todo)}/{len(js)} 塊", flush=True)
        pool(eval_job, todo, a.procs)
    if a.analyse:
        M = json.loads(json.dumps(analyse(), default=float))
        for k, g in M["groups"].items():
            print(f"{k:38s} succ {g['success']['rate']:.3f} strict {g['strict']['rate']:.3f} over {g['over']['rate']:.3f} t {g['t_cycle'] or 0:.2f} acc {g['acc_mm'] or 0:.1f}")
        for k in ("S1", "S2", "S3", "S4"):
            print(k, json.dumps(M[k], ensure_ascii=False)[:6000])
        print("prior", M["prior"]["same"], M["prior"]["n"])


if __name__ == "__main__":
    main()
