"""F009：T204 place 的段邊界協定比較——v3（接回上一段最近 40 000 筆線上轉移）與 v1（清空回放緩衝），各訓練一整段。

T602 第八輪量到續訓前成功率 0.85–0.96 的 5 個 place 段邊界全部下降（評估集 d −0.08 到 −0.32），而 F008c 的協定比較只測了
randplace。place 的 8× 預算點在段起點後 32 000 步，若 v1 在該處仍未恢復，8× 會低估連續訓練。

設計（沿用 F008c：scripts/f008c_segment.py；比較、判定、併入的函式共用）：
* 起點：git `REF`（T602 第八輪）的 models/t602/place_s{0,1,2}_{ckpt.pt,best.pt,log.json,tail.xz}（v1 訓練；s0／s1 為
  448 000 步、第 4 段，s2 為 336 000 步、第 3 段）。三條鏈的起點步數不同，故時間點以相對位置 P1…P5 對齊。
* 兩組都用 `budget.run_session`、同一續訓種子 σ = s + 100k、同一組示範、同樣重設 Adam 動差與目標網路；只差 v3 在示範之後接回
  40 000 筆轉移。v3 在獨立目錄 models/f009/ 訓練；v1 就是 T602 的正式下一段（models/t602/）。
* 段內 actor 快照（不入庫）在驗證集 7000–7199（200 情境，選協定用，與測試、學習曲線評估集不重疊）評估。
* 單次執行只能訓練 4 段，故分兩次：F009a 訓練 v3 三條鏈＋v1 place_s2（place 中剩餘段數最多者）；
  F009b 補 v1 place_s0／s1 後判定。

判定（2026-12-27 訓練前訂定；只在兩組 3 條鏈都齊全後判定，F009a 只報告、不判定；門檻值同 F008c）：
* 主要量 A(組, 鏈)＝段內 5 個等距時間點 P1…P5（間隔 20 000 步，同 F008c；離段起點 12 000、32 000 … 92 000 步，
  s2 為 14 000 … 94 000 步）驗證集成功率的平均。
* W1 整段較高：A(v3) − A(v1) 的 3 鏈平均 ≥ +0.05，且 3 條鏈都 > 0，且情境群集的 95 % 區間下界 > 0。
  雜訊估計：v1 第 2、3 段（只有 place_s0／s1 有兩段）的段內評估平均，鏈內標準差合併 0.038 → 3 鏈平均差的標準誤約 0.031
  （`null_margin`；自由度只有 2、含殘餘學習趨勢；改用每 10 000 步的 10 點為 0.056／0.046，看不出多取點較穩，故不加倍評估量）。
  0.05 約為 1.6 倍標準誤，比 F008c 的 1.9 倍寬鬆，所以 3 條鏈同號與區間下界 > 0 兩個條件不可省。
* W3 段末不較差：段末的 v3 − v1，3 鏈合併（600 對）配對差的 95 % 區間（Agresti & Min）下界 ≥ −0.10。
* 建議：W1 且 W3 → 建議 T602 的 place 改用 v3（由 Dof 決定）；其餘 → 建議 place 維持 v1。
* 次要量（只描述）：W2 續訓後下降＝P1、P2 平均 − 起點；P2（離起點 32 000／34 000 步）的 v3 − v1——place 的 8× 預算點
  （1 264 000 步）離段起點 32 000 步；評估集的恢復步數；段末的週期與放置誤差。

F009_CACHE=<暫存目錄> PYTHONPATH=.:scripts python3 scripts/f009_segment.py --train   # 4 核；已完成的段會跳過
F009_CACHE=<同上>    PYTHONPATH=.:scripts python3 scripts/f009_segment.py --eval    # 驗證集評估 → docs/test-reports/data/<TAG>.json
F009_CACHE=<同上>    PYTHONPATH=.:scripts python3 scripts/f009_segment.py --speed   # 段末策略與腳本的關節速度峰值（前 20 個驗證情境，≈ 20 s）
F009b（快照不入庫，F009a 的逐情境成敗由 JSON 併入；起點策略重評須逐情境相同）：
    PYTHONPATH=. python3 scripts/t602_train.py place_s0 place_s1 <另 2 鏈> --snap-dir $F009_CACHE/v1
    ... f009_segment.py --eval --tag <日期>_F009b --pairs v1:place_s0,v1:place_s1 --merge 2026-12-27_F009a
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
import f008c_segment as F  # noqa: E402
from qa_t9_boundary import git_file  # noqa: E402

from sixaxis import budget as B  # noqa: E402

TAG = "2026-12-27_F009a"
CACHE = Path(os.environ.get("F009_CACHE", "/tmp/f009_cache"))
REF = "3ba55a1"  # T602 第八輪
V3_DIR = B.MODELS / "f009"
SESSION = {"place_s0": 4, "place_s1": 4, "place_s2": 3}  # 本試驗的段序
CHAINS = tuple(SESSION)
BOUNDS = {c: B.session_bounds(B.config("place"))[k] for c, k in SESSION.items()}  # (t0, t1]
STEPS = {c: [(t0 + 19_999) // 10_000 * 10_000 + 20_000 * i for i in range(5)] for c, (t0, _) in BOUNDS.items()}
POINTS = tuple(f"P{i + 1}" for i in range(5))  # 主要量的 5 個時間點（相對位置）
DIP, START, END, P8X = POINTS[:2], "start", "end", "P2"
AT = {c: {**dict(zip(POINTS, STEPS[c], strict=True)), START: BOUNDS[c][0], END: BOUNDS[c][1]} for c in CHAINS}
KEYS = dict(chains=CHAINS, points=POINTS, dip=DIP, start=START, end=END)
VAL_SEEDS, CHUNK, DATA = F.VAL_SEEDS, 25, F.DATA
GATE = {"W1_mean": 0.05, "W3_lo": -0.10}
TRAIN = [("v3", c) for c in CHAINS] + [("v1", "place_s2")]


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
    if n > SESSION[chain]:
        return {"group": group, "name": chain, "skipped": True}
    if n < SESSION[chain]:
        raise RuntimeError(f"{chain}: 已完成 {n} 段，起點應為 {SESSION[chain]} 段")
    c = B.Chain.parse(chain)
    kw = {"carry": "tail", "save_tail": B.TAIL_N} if group == "v3" else {}
    return {"group": group, **B.run_session(c.task, c.seed, group_dir(group), snap_dir=CACHE / group, **kw)}


def actor_state(run: str, chain: str) -> dict:
    """run ＝ "start" 或 "<組>_<時間點>"（時間點＝P1…P5 或 end）。"""
    import io

    import torch

    if run == START:
        return torch.load(io.BytesIO(git_file(REF, f"models/t602/{chain}_ckpt.pt")), weights_only=True)["actor"]
    g, at = run.split("_")
    t = AT[chain][at]
    p = B.snap_path(CACHE / g, chain, t)
    if not p.exists() and at == END:  # 段末策略也在入庫的 checkpoint（下一段會覆寫，故核對步數）
        ck = torch.load(group_dir(g) / f"{chain}_ckpt.pt", weights_only=True)
        if int(ck["num_timesteps"]) != t:
            raise RuntimeError(f"{g} {chain}：checkpoint 已是 {ck['num_timesteps']} 步，不是 {t}")
        return ck["actor"]
    return torch.load(p, weights_only=True)


def eval_job(args: tuple[str, str, int]) -> tuple:
    chain, run, i = args
    out = CACHE / f"val_{chain}_{run}_{i}.json"
    if not out.exists():
        import torch

        torch.set_num_threads(1)
        rows = B.eval_actor(actor_state(run, chain), "place", VAL_SEEDS[i:i + CHUNK])
        out.write_text(json.dumps([{k: r[k] for k in F.KEEP} for r in rows]))
    return chain, run, json.loads(out.read_text())


def evaluate(pairs: list[tuple[str, str]], n: int = 4) -> dict:
    """pairs ＝ [(組, 鏈)]；回傳 {組或 "start": {鏈: {時間點: 紀錄}}}。"""
    jobs = [(c, START, i) for c in dict.fromkeys(c for _, c in pairs) for i in range(0, 200, CHUNK)]
    jobs += [(c, f"{g}_{p}", i) for p in (*POINTS, END) for g, c in pairs for i in range(0, 200, CHUNK)]
    rows: dict = {}
    with get_context("spawn").Pool(n) as pool:
        for c, r, x in pool.imap_unordered(eval_job, jobs, chunksize=1):
            rows.setdefault((c, r), []).extend(x)
    out: dict = {}
    for (c, r), x in rows.items():
        g, p = (START, START) if r == START else r.split("_")
        out.setdefault(g, {}).setdefault(c, {})[p] = F.record(x)
    order = (START, *POINTS, END)
    return {g: {c: {p: r[p] for p in order if p in r} for c, r in sorted(x.items())} for g, x in out.items()}


SPEED_SEEDS = VAL_SEEDS[:20]


def speed_job(who: tuple[str, str] | None) -> dict:
    """各回合的關節速度峰值（每控制步取樣，2 ms 子步間的峰值可能更高）對模型上限 `RobotParams.qd_max`（180 deg/s）。
    who＝(組, 鏈) 的段末策略；None＝T204 腳本基準。RL 環境的動作界限只有 TCP 速度與力矩飽和，沒有關節速度上限。"""
    import torch

    from sixaxis.rlplace import ScriptedPlacePolicy, run_place_episode
    from sixaxis.rltrain import SB3Policy

    torch.set_num_threads(1)
    env = B.make_env("place")
    if who is None:
        pol = ScriptedPlacePolicy(env)
    else:
        model = B._new_model("place", env, 0, {}, buffer_size=1)[0]
        model.policy.actor.load_state_dict(actor_state(f"{who[0]}_{END}", who[1]))
        pol = SB3Policy(model)
    rows = [run_place_episode(env, pol, s, record=True) for s in SPEED_SEEDS]
    peak = np.degrees(np.array([np.abs(e["log"]["qd"]).max(axis=0) for e in rows]))
    lim = float(np.degrees(env.robot.qd_max[0]))
    env.close()
    return {"policy": "script" if who is None else f"{who[0]} {who[1]}", "n": len(rows), "limit_deg_s": lim,
            "over": int((peak.max(axis=1) > lim).sum()), "median_peak": float(np.median(peak.max(axis=1))),
            "max_per_joint": peak.max(axis=0).tolist(), "success": int(sum(e["success"] for e in rows))}


def null_margin(logs: dict[str, dict], ks=(2, 3)) -> dict:
    """v1 第 2、3 段（place_s0／s1 才有兩段）段內評估平均 → 鏈內標準差與 3 鏈平均差的標準誤。
    取 P1…P5（間隔 20 000 步）與每 10 000 步的 10 點兩種。含殘餘的學習趨勢，自由度只有 2。"""
    def mean(L: dict, k: int, step: int) -> float:
        t0, t1 = B.session_bounds(B.config("place"))[k]
        y = {c["timesteps"]: c["success_rate"] for c in L["curve"]}
        return float(np.mean([y[t] for t in range((t0 + 19_999) // 10_000 * 10_000, t1, 10_000)][::step]))

    out: dict = {}
    for name, step in (("5pt", 2), ("10pt", 1)):
        m = {c: [mean(L, k, step) for k in ks] for c, L in logs.items()}
        sd = float(np.sqrt(np.mean([np.var(v, ddof=1) for v in m.values()])))
        out[name] = {"segment_means": m, "sd_within": sd, "se_diff": sd * float(np.sqrt(2 / len(CHAINS)))}
    return out


def start_logs() -> dict[str, dict]:
    return {c: json.loads(git_file(REF, f"models/t602/{c}_log.json")) for c in CHAINS}


def compare(val: dict) -> dict:
    """`f008c_segment.compare` ＋ P2（8× 預算點的段內位置）的 v3 − v1。"""
    from sixaxis.compare import mcnemar_exact
    from sixaxis.stats import paired_diff_ci

    C = F.compare(val, **KEYS)
    both = C["chains_both"]
    if both:
        a, b = (np.concatenate([F.matrix(val, g, c, (P8X,))[:, 0] > 0.5 for c in both]) for g in ("v1", "v3"))
        m = mcnemar_exact(a, b)
        C["at_8x"] = {"per_chain": {c: val["v3"][c][P8X]["rate"] - val["v1"][c][P8X]["rate"] for c in both},
                      "pooled": {**m, **paired_diff_ci(m["n10"], m["n01"], 200 * len(both))}}
    return C


def decide(C: dict) -> dict:
    return F.decide(C, CHAINS, GATE)


def summary(val: dict, pairs: list[tuple[str, str]], tag: str = TAG, base: dict | None = None) -> dict:
    import stable_baselines3
    import torch

    train = {g: {c: F.segment_curve(B.read_log(group_dir(g), c), BOUNDS[c][0], SESSION[c]) for g_, c in pairs if g_ == g}
             for g in ("v3", "v1")}
    merged = F.merge(val, train, base) if base else None
    val, train = ({g: dict(sorted(x.items())) for g, x in d.items()} for d in (val, train))
    C = compare(val)
    logs = start_logs()
    return {"tag": tag, "merged": merged, "ref": REF, "at": AT, "session": SESSION, "gate": GATE,
            "val_seeds": [VAL_SEEDS[0], VAL_SEEDS[-1]], "pairs": [list(p) for p in pairs],
            "versions": {"numpy": np.__version__, "torch": torch.__version__, "sb3": stable_baselines3.__version__,
                         "python": sys.version.split()[0], "cpu": B.cpu_name()},
            "null": null_margin({c: logs[c] for c in ("place_s0", "place_s1")}), "val": val, "compare": C,
            "decision": decide(C), "train": train,
            "remaining_place": sum(len(B.session_bounds(B.config("place"))) - k - 1 for k in SESSION.values())}


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    if "--train" in sys.argv:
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
        print(json.dumps(M["compare"], indent=1), M["decision"], M["eval_wall_s"])
    if "--speed" in sys.argv:
        tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else TAG
        with get_context("spawn").Pool(4) as pool:
            rows = pool.map(speed_job, [None, *TRAIN], chunksize=1)
        p = DATA / f"{tag}.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "speed": rows}, indent=1, ensure_ascii=False))
        print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
