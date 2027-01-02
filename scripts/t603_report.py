"""T603 估測時效與動作歷史：加進觀測後，相機條件的取放有沒有改善。

背景（T302b）：策略的觀測裡沒有「估測已經多久沒更新」，物件在看不到時被推走，策略分辨不出來。建議：觀測加入時效與過去動作。
T302b 從頭訓練只到 16 %（瓶頸是策略技能）；F011b、F011c、T602 的結論是由既有策略在修正後環境（`TRAIN_KW`）接續較可行，
續訓後先降後升、約 60 000 步才恢復，單一存檔起伏約 0.1，要比較多個時間點的平均。

拆成兩次執行（一次最多 4 段訓練）
---------------------------------
T603a（2027-01-02）：觀測與權重擴充、起點策略的基準、資訊量分析、前兩對訓練。**不判定**。
T603b：後兩對訓練、四對齊全後依下列判準判定、200 個測試情境的最終評估。

設計（訓練前提交；看到結果後不修改，另外加做的分析在報告中標明）
------------------------------------------------------------------
* 起點：models/f008c/rand_s{0,1,2}_ckpt.pt（966 000 步、T205 隨機取放、舊環境訓練；T602 收尾已在修正後環境評估過）。
* 兩組，只差觀測：aug＝42 維＋估測時效 1 維＋過去 4 步動作 20 維（`rlhist`；新輸入權重由 0 開始，起始策略與原策略相同）；
  base＝原 42 維。其他都相同：修正後環境、T302b 的誤差模型相機（每回合標定偏差 0–10 mm、射線遮擋、10 Hz、延遲 50 ms、預拍）、
  SAC、100 個腳本示範在新環境收集、回放緩衝由空白開始、96 000 步。段長取 96 000 是依 F011c 的速度，使一次執行約 40 分鐘。
* 四對：訓練種子 0、1、2 分別由鏈 0、1、2 開始；第四對＝訓練種子 11、起點鏈 1（相機條件基準成功率居中的鏈）。
* 主要量：相機條件（渲染 RGB-D＋估測器，同 T302 的 cam）、驗證集 7000–7199 的成功率，取 60 000、72 000、84 000、96 000 步
  四個時間點的平均（後段平均）；比較 aug − base，同情境、同種子配對。
* 判準（四對齊全才判定）
  A1 改善相機條件：後段平均 aug − base，四對平均 ≥ +0.03，以情境為群集的 95 % 區間下界 > 0，而且每一對都 ≥ −0.05。
     門檻 +0.03 的依據：基準評估中，遮擋造成的損失（誤差模型不遮擋 − 有遮擋）平均只有 0.067，約取一半。
  A2 改善來自感知：[相機條件的 aug − base] − [無感知誤差條件（clean）的 aug − base] 的 95 % 區間下界 > 0。
     A1 成立但 A2 不成立 → 只能說「多了觀測對取放有幫助」，不能說「改善了感知造成的落差」（動作歷史也補上了
     指令加速度限制的狀態，這與相機無關）。比值 cam/clean 與條件保留率 P(cam 成 | clean 成) 一併列出（T302b：結論隨尺度而變）。
  A3 策略真的使用新觀測：aug 策略在評估時把時效固定為 0.05 s，或把動作歷史固定為 0，至少一種使成功率下降（95 % 區間上界 < 0；
     誤差模型條件 model0，同樣四個時間點）。
  A4 採用（T603b）：固定評估集（5000–5049）挑選的最佳存檔，在 200 個測試情境的相機條件，aug − base 的區間下界 > 0，
     而且高於起點策略直接移植。不論結果，腳本＋預拍（相機條件接近 100 %）仍是建議的工作站做法。
* 限制（事先知道）：四對只有三個起點；以「對」為單位的區間很寬（逐對標準差若 0.07，四對平均的 95 % 區間約 ±0.11），
  所以 A1–A3 的區間只含情境抽樣，逐對結果另列。續訓同時換了環境、相機條件與觀測來源，起點對續訓後的差不能歸因於單一原因。
訓練前看過的資料：起點策略的基準評估（驗證集；cam 0.670／0.500／0.490、clean 0.820／0.580／0.560、
  model0 0.715／0.520／0.490、noocc 0.795／0.585／0.545）。據此訂 A1 的門檻與第四對的起點。

T603b 的補充規定（2027-01-02，後兩對訓練前提交；判準 A1–A4 不變）
------------------------------------------------------------------
已知 T603a 的結果：種子 0、1 的 aug − base（cam 後段平均）為 −0.066、+0.171，A1 因逐對下限已確定不成立。所以 T603b 不是再檢驗一次 A1，
而是估計效果的大小與種子間差異。事先寫明：
* 種子 0、1 的逐情境成敗直接取自 T603a 的 JSON（段內快照不入庫）；以入庫的段末存檔（＝96 000 步快照）在 cam 條件重評種子 0、1
  兩組共 4 × 25 個情境，逐情境成敗必須與 JSON 相同才可併入（`--check`）。
* 種子間差異：四對 aug − base 的標準差與其 95 % 區間（卡方），以對為單位的 t 區間，以及「要使 t 區間半寬 ≤ 0.05 需要幾對」。
  以對為單位的 t 區間含 0 時，報告只能寫「沒有可重複的效果」，不得由情境群集區間下結論。
  種子 1 與 11 的起點鏈相同：兩者的差只含訓練種子，用來說明差異不只來自起點。
* A2：原定義（clean，時效恆為 0）與修正版（`clean_age`：位置真值、時效同相機）並列，以修正版為準（T603a 已寫明）。
* A3：另列時效換成時鐘的結果；若換成時鐘的差的區間含 0 且 |差| < 0.03，寫「時效的作用和時鐘分不出差別」。
* A4：四對的固定評估集最佳存檔在 200 個測試情境（T207 的 1000–1199）的 cam 條件；「高於起點」以 aug − 起點（同鏈）的情境群集區間
  下界 > 0 判定（檔頭原文未寫明點估計或區間，這裡取較嚴格的）。另列 clean 條件（aug 用 clean_age）供比值與保留率，不影響判定。
* 失敗型態：cam 的 200 情境測試與驗證後段，分類同 T603a（閉合時估測已失準／從未閉合／估測正常而失敗）。

PYTHONPATH=. python3 scripts/t603_report.py --part b --check --train --eval --posthoc --test --analyse   # T603b（各步驟可分開執行）
PYTHONPATH=. python3 scripts/t603_report.py --base       # 起點策略 6 條件＋腳本，4 行程約 17 分鐘
PYTHONPATH=. python3 scripts/t603_report.py --info       # 資訊量分析的資料，約 2 分鐘
PYTHONPATH=. python3 scripts/t603_report.py --train      # 4 行程約 40 分鐘；期間不並行其他工作
PYTHONPATH=. python3 scripts/t603_report.py --eval       # 4 行程，逐組快取，可續跑
PYTHONPATH=. python3 scripts/t603_report.py --analyse    # → docs/test-reports/data/<TAG>.json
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
from sixaxis import rlhist as H  # noqa: E402

TAG, DATA = "2027-01-02_T603a", F.DATA
CACHE = Path(os.environ.get("T603_CACHE", F.ROOT / "data" / "t603_runs"))
DIR, SNAP, CHUNK = B.MODELS / "t603", CACHE / "snap", 25
ARMS = {"aug": {"use_age": True, "k_act": H.K_ACT}, "base": {"use_age": False, "k_act": 0}}
LEVEL = 0.01  # 訓練環境每回合標定偏差 0–10 mm（同 T302b）
START_SHA = {0: "1d208a7aa469ecf8", 1: "3753fd9c570664df", 2: "29520ab7799e2777"}
PAIRS = {0: 0, 1: 1, 2: 2, 11: 1}  # 訓練種子 → 起點鏈（第四對的起點＝相機條件基準成功率居中的鏈）
NOW = (0, 1)  # T603a 訓練的配對
TAG_B, NOW_B = "2027-01-02_T603b", (2, 11)  # T603b 訓練的配對；判定用四對
R, EVERY = B.ALL_TASKS["histplace"]["R"], 12_000
LATE, EARLY = (60_000, 72_000, 84_000, 96_000), (24_000, 48_000)
GATE = {"A1": 0.03, "chain": -0.05}
SETS = {"val": list(range(7000, 7200)), "test": F.C.SEEDS, "info": list(range(8000, 8200))}
CONDS = ("gt", "clean", "cam", "model0", "noocc", "model10")  # 起點策略的基準條件
FROZEN_MM = 5.0  # 同 T302b：閉合前估測誤差超過 5 mm 只會來自「看不到時被移動」


# ---------------------------------------------------------------------- 訓練
def start_ckpt(chain: int) -> dict:
    import io

    import torch

    raw = (B.MODELS / "f008c" / f"rand_s{chain}_ckpt.pt").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if not sha.startswith(START_SHA[chain]):
        raise RuntimeError(f"rand_s{chain}: 起點 checkpoint 已改變（{sha[:16]}）")
    return torch.load(io.BytesIO(raw), weights_only=True) | {"sha256": sha}


def env_kwargs(arm: str) -> dict:
    return {"percept": "model", "level": LEVEL, **ARMS[arm], **DT.TRAIN_KW}


def train_job(a) -> dict:
    arm, seed = a
    d, name = DIR / arm, f"hist_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    cfg = dict(mults=[1], eval_freq=EVERY, env_kwargs=env_kwargs(arm))
    log = B.read_log(d, name)
    if log is None:
        ck = start_ckpt(PAIRS[seed])
        log = {"name": name, "task": "histplace", "seed": seed, "cfg": B._jsonable(B.config("histplace", **cfg)), "sessions": [], "curve": [],
               "best": None, "budgets": {}, "init_from": {"path": f"models/f008c/rand_s{PAIRS[seed]}_ckpt.pt", "sha256": ck["sha256"],
                                                          "timesteps": int(ck["num_timesteps"]), "n_obs": [H.N_BASE, H.n_obs(**ARMS[arm])]}}
        (d / f"{name}_log.json").write_text(json.dumps(log, indent=1))
    if log["sessions"]:
        return {"name": f"{arm}/{name}", "skipped": True}
    ck = H.expand_weights(start_ckpt(PAIRS[seed]), H.n_obs(**ARMS[arm]))
    r = B.run_session("histplace", seed, d, snap_dir=SNAP / arm, init=ck, **cfg)
    for kind in ("last", "best"):  # 段末只有一個預算點：與 _ckpt／_best 重複，不保留
        B.snapshot_path(d, name, 1, kind).unlink(missing_ok=True)
    return {**r, "name": f"{arm}/{name}"}


# ---------------------------------------------------------------------- 評估
def load_policy(env, run: str, s: int, blank: str | None = None):
    """run＝start（起點策略直接移植；s＝鏈）／scripted／<arm>_t<步數>／<arm>_end／<arm>_best（s＝訓練種子）。"""
    import torch

    from sixaxis.rltrain import SB3Policy

    if run == "scripted":
        from sixaxis.rlrand import ScriptedRandPlacePolicy

        pol = ScriptedRandPlacePolicy(env)
        return env.hook.wrap_policy(pol) if env.hook else pol
    if run == "start":
        arm, sd = "base", start_ckpt(s)["actor"]
    else:
        arm, pt = run.split("_")
        name = f"hist_s{s}"
        p = (B.snap_path(SNAP / arm, name, int(pt[1:])) if pt[0] == "t" else DIR / arm / f"{name}_{'ckpt' if pt == 'end' else 'best'}.pt")
        sd = torch.load(p, weights_only=True)
        sd = sd["actor"] if pt == "end" else sd
    e = B.make_env("histplace", {**ARMS[arm], **DT.TRAIN_KW, "percept": None})
    model, _ = B._new_model("histplace", e, 0, {}, buffer_size=1)
    e.close()
    model.policy.actor.load_state_dict(sd)
    return H.HistPolicy(SB3Policy(model), H.n_obs(**ARMS[arm]), use_age=ARMS[arm]["use_age"], blank=blank)


def _file(st, cond, run, s, blank, i) -> Path:
    return CACHE / f"ev_{st}_{cond}_{run}_{s}_{blank or 'full'}_{i}.json"


def eval_job(a) -> str:
    st, cond, run, s, blank, i = a
    out = _file(*a)
    if not out.exists():
        import torch

        torch.set_num_threads(1)
        env = H.make_cond(cond, DT.TRAIN_KW)
        pol = load_policy(env, run, s, blank)
        rows = [H.run_hist_episode(env, pol, sd) for sd in SETS[st][i:i + CHUNK]]
        env.close()
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, default=float))
        tmp.rename(out)
    return out.name


def rows_of(st, cond, run, s, blank=None) -> list[dict]:
    r = [x for i in range(0, 200, CHUNK) for x in json.loads(_file(st, cond, run, s, blank, i).read_text())]
    assert [x["seed"] for x in r] == SETS[st]
    return r


BASE = [("val", c, "start", s, None) for c in ("cam", "clean", "model0", "noocc", "gt", "model10") for s in range(3)] + \
    [("val", "cam", "scripted", 0, None)]


def posthoc_groups(seeds=NOW) -> list[tuple]:
    """看到 T603a 結果後加做：clean 條件的時效恆為 0，是訓練時沒有的輸入 → 真值位置＋相機時效；時效換成單純的時鐘。"""
    return [("val", c, f"aug_t{t}", s, b) for s in seeds for t in LATE for c, b in (("clean_age", None), ("model0", "clock"))]


def trained_groups(seeds=NOW) -> list[tuple]:
    """依重要性排序：主要量（cam 後段）→ clean 後段 → 新增觀測換成固定值 → 前段。"""
    g = [("val", c, f"{arm}_t{t}", s, None) for c in ("cam", "clean") for s in seeds for t in LATE for arm in ARMS]
    g += [("val", "model0", f"aug_t{t}", s, b) for s in seeds for t in LATE for b in (None, "age", "act")]
    return g + [("val", "model0", f"{arm}_t{t}", s, None) for s in seeds for t in EARLY for arm in ARMS]


def test_groups() -> list[tuple]:
    """T603b：200 個測試情境。先 cam（A4），再 clean（比值與保留率；aug 的時效取自影子估測器，見 `clean_age`）。"""
    runs = [("start", s) for s in range(3)] + [(f"{arm}_best", s) for s in PAIRS for arm in ARMS]
    g = [("test", "cam", r, s, None) for r, s in runs] + [("test", "cam", "scripted", 0, None)]
    return g + [("test", "clean_age" if r == "aug_best" else "clean", r, s, None) for r, s in runs]


CHECK = [("val", "cam", f"{arm}_end", s, None) for s in NOW for arm in ARMS]  # 重現檢查：入庫的段末存檔＝T603a 的 96 000 步快照


def check_repro(chunks=(0,)) -> dict:
    """種子 0、1 的段末存檔重評（cam、每組 25 情境）與 T603a JSON 的逐情境成敗比對。"""
    rows = json.loads((DATA / f"{TAG}.json").read_text())["rows"]
    out = {}
    for st, c, run, s, b in CHECK:
        arm = run.split("_")[0]
        new = [x["success"] for i in chunks for x in json.loads(_file(st, c, run, s, b, i).read_text())]
        old = rows[f"{st}/{c}/{arm}_t{LATE[-1]}_s{s}"]["success"]
        out[f"{arm}/s{s}"] = {"n": len(new), "same": sum(int(a) == int(b_) for a, b_ in zip(new, old, strict=False))}
    return out


# ---------------------------------------------------------------------- 資訊量：觀測能不能看出估測已失準
def info_job(a) -> str:
    """起點策略在 model0（誤差模型相機，無標定偏差）跑 25 個情境，記錄第一次閉合之前每一步的 63 維觀測與估測誤差。"""
    s, i = a
    out = CACHE / f"info_{s}_{i}.npz"
    if not out.exists():
        import torch

        torch.set_num_threads(1)
        env = H.make_cond("model0", DT.TRAIN_KW)
        pol = load_policy(env, "start", s)
        X, y, g, k = [], [], [], []
        for sd in SETS["info"][i:i + CHUNK]:
            o, _ = env.reset(seed=sd)
            term = trunc = False
            while not (term or trunc) and env.grip_cmd <= 0:
                e = env.hook.trace[-1]
                X.append(o)
                y.append(1e3 * np.hypot(e[1], e[2]))
                g.append(sd)
                k.append(env.k)
                o, _, term, trunc, _ = env.step(pol(o))
        env.close()
        np.savez_compressed(out, X=np.array(X, np.float32), err=np.array(y), seed=np.array(g), k=np.array(k), chain=np.full(len(k), s))
    return out.name


def info_analysis() -> dict:
    """每一步「估測誤差 > 5 mm」的可辨識程度：梯度提升樹，情境分組 5 折的折外預測，合併後算 AUC；
    區間以情境為單位重抽 1000 次。"""
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    D = [np.load(CACHE / f"info_{s}_{i}.npz") for s in range(3) for i in range(0, 200, CHUNK)]
    X, err, seed, k, chain = (np.concatenate([d[q] for d in D]) for q in ("X", "err", "seed", "k", "chain"))
    y, age = err > FROZEN_MM, X[:, 42] * H.AGE_MAX
    b, a, h = list(range(42)), [42], list(range(43, 63))
    sets = {"age": X[:, a], "step": k[:, None], "base": X[:, b], "base+age": X[:, b + a], "base+act": X[:, b + h], "all": X}
    fold = np.zeros(len(y), int)
    for j, (_, te) in enumerate(GroupKFold(5).split(X, y, seed)):
        fold[te] = j
    P = {}
    for nm, Z in sets.items():
        P[nm] = np.zeros(len(y))
        for j in range(5):
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
            P[nm][fold == j] = m.fit(Z[fold != j], y[fold != j]).predict_proba(Z[fold == j])[:, 1]
    rng, seeds = np.random.default_rng(0), np.unique(seed)
    idx = {q: np.flatnonzero(seed == q) for q in seeds}
    auc = {nm: float(roc_auc_score(y, p)) for nm, p in P.items()}
    boot = {nm: [] for nm in P}
    for _ in range(1000):
        i = np.concatenate([idx[q] for q in rng.choice(seeds, len(seeds))])
        if 0 < y[i].sum() < len(i):
            for nm, p in P.items():
                boot[nm].append(roc_auc_score(y[i], p[i]))
    B_ = {nm: np.array(v) for nm, v in boot.items()}
    ci = lambda v: [float(q) for q in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    ep = {(c, q) for c, q in zip(chain, seed, strict=True)}
    bad = {(c, q) for c, q, w in zip(chain, seed, y, strict=True) if w}
    fresh, touch = age <= 0.1001, (X[:, 20] > 0.5) | (X[:, 21] > 0.5)  # obs[20:22]＝兩指墊接觸
    hit = {nm: float(np.mean(p[y] > np.quantile(p[~y], 0.95))) for nm, p in P.items()}  # 誤報 5 % 的步時，命中的比例
    first = {}
    for c, q, t, w in zip(chain, seed, k, y, strict=True):
        if w:
            first.setdefault((c, q), t)
    return {"hit_at_5pct": hit, "touch": {"stale": float(touch[y].mean()), "ok": float(touch[~y].mean())}, "t_first": float(0.05 * np.median(list(first.values()))),
            "n_steps": len(y), "n_pos": int(y.sum()), "n_ep": len(ep), "n_ep_pos": len(bad), "frac_stale": float(np.mean(~fresh)),
            "age_vs_step": float(spearmanr(age, k).statistic), "age_is_clock": float(np.mean(np.isclose(age, 0.05 * k))),
            "err_pos_median": float(np.median(err[y])) if y.any() else None, "pos_when_fresh": int((y & fresh).sum()),
            "auc": {nm: {"auc": auc[nm], "ci": ci(B_[nm])} for nm in P},
            "gain": {nm: {"d": auc[nm] - auc["base"], "ci": ci(B_[nm] - B_["base"])} for nm in ("base+age", "base+act", "all")}}


# ---------------------------------------------------------------------- 分析
def succ(rows) -> np.ndarray:
    return np.array([r["success"] for r in rows], float)


def failure(rows) -> dict:
    """相機條件的失敗分類（定義同 T302b `_failure`）：閉合依據的估測誤差 > 5 mm／從未閉合／估測正常而失敗。"""
    ok = succ(rows) > 0
    fz = np.array([(r.get("eclose_xy") or 0.0) > FROZEN_MM for r in rows])
    cl = np.array([bool(r.get("closed")) for r in rows])
    return {"n": len(rows), "success": float(ok.mean()), "fail_frozen": float(np.mean(~ok & fz)), "fail_noclose": float(np.mean(~ok & ~fz & ~cl)),
            "fail_other": float(np.mean(~ok & ~fz & cl)), "frozen": float(fz.mean()), "k_frozen": int(fz.sum()),
            "succ_frozen": float(ok[fz].mean()) if fz.any() else None, "succ_ok_est": float(ok[~fz].mean()) if (~fz).any() else None}


def retention(a: np.ndarray, b: np.ndarray) -> dict:
    """a＝無感知誤差（clean）、b＝相機（cam）的成敗：比值、落差、保留率 P(b|a)、救回率 P(b|非 a)。可為多個時間點（情境 × m）。"""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return {"a": float(a.mean()), "b": float(b.mean()), "gap": float(a.mean() - b.mean()), "ratio": float(b.mean() / a.mean()) if a.any() else None,
            "keep": float(b[a > 0].mean()) if a.any() else None, "rescue": float(b[a == 0].mean()) if (a == 0).any() else None}


def contrast(A: np.ndarray, B_: np.ndarray) -> dict:
    """情境為群集的配對差 B − A；A、B_：情境 × 配對 ×（時間點）。附逐配對的差與（≥ 2 對時）以配對為單位的 t 區間。"""
    from sixaxis.stats import cluster_diff_ci, seed_summary

    A, B_ = (x.reshape(200, x.shape[1], -1).mean(axis=2) for x in (A, B_))
    return {"pooled": cluster_diff_ci(A, B_), "pair": [cluster_diff_ci(A[:, [j]], B_[:, [j]]) for j in range(A.shape[1])],
            "between": seed_summary((B_ - A).mean(axis=0))}


def decide(cam: dict, did: dict, blank: dict, test: dict | None = None) -> dict:
    """判準（檔頭）：A1 相機條件改善、A2 改善來自感知、A3 策略真的使用新觀測；四對齊全（T603b）才算數。"""
    d = [p["diff"] for p in cam["pair"]]
    A1 = bool(cam["pooled"]["diff"] >= GATE["A1"] and cam["pooled"]["lo"] > 0 and min(d) >= GATE["chain"])
    return {"A1": A1, "A2": bool(did["pooled"]["lo"] > 0), "A3": bool(any(b["pooled"]["hi"] < 0 for b in blank.values())), "n_pairs": len(d),
            "final": len(d) == len(PAIRS)}


COLS = (("t_cycle", 2), ("acc_mm", 1), ("eclose_xy", 2), ("age_close", 2), ("steps", 0))


def compact(rows: list[dict]) -> dict:
    """逐情境結果的精簡欄位（種子依 SETS 順序）：成敗／碰撞／有無閉合以 0/1 字串，其餘四捨五入。"""
    bits = {k: "".join("1" if r.get(k) else "0" for r in rows) for k in ("success", "collision", "closed")}
    f = lambda v, d: None if v is None else round(float(v), d)  # noqa: E731
    return bits | {k: [f(r.get(k), d) for r in rows] for k, d in COLS if any(r.get(k) is not None for r in rows)}


def expand(c: dict) -> list[dict]:
    n = len(c["success"])
    return [{k: (v[i] == "1" if isinstance(v, str) else v[i]) for k, v in c.items()} for i in range(n)]


def key(g) -> str:
    st, cond, run, s, blank = g
    return f"{st}/{cond}/{run}_s{s}" + (f"/{blank}" if blank else "")


def analyse_base(R: dict) -> dict:
    """起點策略直接移植到修正後環境：各觀測條件的成功率、遮擋造成的損失（＝看得見遮擋時能補回的上限）。"""
    from sixaxis.stats import seed_summary

    S = {(c, s): succ(R[f"val/{c}/start_s{s}"]) for c in CONDS for s in range(3)}
    st = lambda c: np.array([S[c, s] for s in range(3)]).T  # noqa: E731
    return {"rate": {c: seed_summary([S[c, s].mean() for s in range(3)]) for c in CONDS},
            "loss": {f"{a}-{b}": contrast(st(b), st(a)) for a, b in (("noocc", "model0"), ("clean", "cam"), ("gt", "cam"), ("model0", "model10"), ("cam", "model0"))},
            "retention": {c: [retention(S["clean", s], S[c, s]) for s in range(3)] for c in ("cam", "model0", "noocc")},
            "failure": {c: failure([r for s in range(3) for r in R[f"val/{c}/start_s{s}"]]) for c in ("cam", "model0", "noocc")},
            "failure_chain": {s: failure(R[f"val/cam/start_s{s}"]) for s in range(3)}}


def analyse_trained(R: dict, seeds) -> dict:
    """後段平均的配對比較（aug − base）、感知專屬的部分、固定新觀測的影響、失敗型態。"""
    T = lambda c, arm, pts, b=None: np.array(  # noqa: E731
        [[succ(R[f"val/{c}/{arm}_t{t}_s{s}" + (f"/{b}" if b else "")]) for s in seeds] for t in pts]).transpose(2, 1, 0)
    cam, cln = ({arm: T(c, arm, LATE) for arm in ARMS} for c in ("cam", "clean"))
    rate = {c: {arm: {s: [float(x) for x in M_[arm][:, j].mean(axis=0)] for j, s in enumerate(seeds)} for arm in ARMS} for c, M_ in (("cam", cam), ("clean", cln))}
    did = contrast(cln["aug"] - cln["base"], cam["aug"] - cam["base"])
    blank = {b: contrast(T("model0", "aug", LATE), T("model0", "aug", LATE, b)) for b in ("age", "act")}
    d = {"cam": contrast(cam["base"], cam["aug"]), "clean": contrast(cln["base"], cln["aug"])}
    return {"rate": rate, "early": {arm: {s: [float(x) for x in T("model0", arm, EARLY)[:, j].mean(axis=0)] for j, s in enumerate(seeds)} for arm in ARMS},
            "diff": d, "did": did, "blank": blank, "decision": decide(d["cam"], did, blank),
            "start": {c: {arm: contrast(np.array([succ(R[f"val/{c}/start_s{PAIRS[s]}"]) for s in seeds]).T[:, :, None], M_[arm]) for arm in ARMS}
                      for c, M_ in (("cam", cam), ("clean", cln))},
            "retention": {arm: {s: retention(cln[arm][:, j], cam[arm][:, j]) for j, s in enumerate(seeds)} for arm in ARMS},
            "failure": {arm: failure([r for s in seeds for t in LATE for r in R[f"val/cam/{arm}_t{t}_s{s}"]]) for arm in ARMS},
            "age_close": {arm: float(np.median([r["age_close"] for s in seeds for t in LATE for r in R[f"val/cam/{arm}_t{t}_s{s}"] if r.get("age_close") is not None]))
                          for arm in ARMS}}


def analyse_posthoc(R: dict, seeds) -> dict:
    """事後分析（不在判準內）：T603a 看到 aug 策略在 clean 反而比 cam 差之後加做。"""
    T = lambda c, arm, b=None: np.array(  # noqa: E731
        [[succ(R[f"val/{c}/{arm}_t{t}_s{s}" + (f"/{b}" if b else "")]) for s in seeds] for t in LATE]).transpose(2, 1, 0)
    ca, cam, cln, m0 = T("clean_age", "aug"), {a: T("cam", a) for a in ARMS}, {a: T("clean", a) for a in ARMS}, T("model0", "aug")
    return {"rate_clean_age": {s: [float(x) for x in ca[:, j].mean(axis=0)] for j, s in enumerate(seeds)},
            "clean_age-clean": contrast(cln["aug"], ca), "clean_age-base": contrast(cln["base"], ca),
            "did_age": contrast(ca - cln["base"], cam["aug"] - cam["base"]), "clock-model0": contrast(m0, T("model0", "aug", "clock")),
            "model0": {s: float(m0[:, j].mean()) for j, s in enumerate(seeds)},
            "retention": {s: retention(ca[:, j], cam["aug"][:, j]) for j, s in enumerate(seeds)}}


def spread(d, half: float = 0.05) -> dict:
    """種子間差異：逐對差的標準差與 95 % 卡方區間；t 區間半寬 ≤ half 所需的對數（以目前標準差與其區間兩端估計）。"""
    from scipy import stats

    d = np.asarray(d, float)
    n, s = len(d), float(d.std(ddof=1))
    lo, hi = (float(s * np.sqrt((n - 1) / stats.chi2.ppf(q, n - 1))) for q in (0.975, 0.025))

    def need(sd):
        m = np.arange(2, 20_000)
        return int(m[np.argmax(stats.t.ppf(0.975, m - 1) * sd / np.sqrt(m) <= half)])

    return {"sd": s, "sd_ci": [lo, hi], "half": half, "n_need": need(s), "n_need_ci": [need(lo), need(hi)]}


def analyse_test(R: dict) -> dict:
    """A4：固定評估集最佳存檔在 200 個測試情境。aug − base 與 aug − 起點（同鏈）的情境群集區間。"""
    ps = list(PAIRS)
    S_ = lambda c, run, ss: np.array([succ(R[f"test/{c}/{run}_s{s}"]) for s in ss]).T[:, :, None]  # noqa: E731
    ch = [PAIRS[s] for s in ps]
    a, b, st = S_("cam", "aug_best", ps), S_("cam", "base_best", ps), S_("cam", "start", ch)
    ab, as_, bs = contrast(b, a), contrast(st, a), contrast(st, b)
    fail = lambda run, ss: failure([r for s in ss for r in R[f"test/cam/{run}_s{s}"]])  # noqa: E731
    ret = lambda c, run, ss: {s: retention(succ(R[f"test/{c}/{run}_s{s}"]), succ(R[f"test/cam/{run}_s{s}"])) for s in ss}  # noqa: E731
    return {"rate": {"start": {s: float(succ(R[f"test/cam/start_s{s}"]).mean()) for s in range(3)}, "scripted": float(succ(R["test/cam/scripted_s0"]).mean())}
            | {arm: {s: float(succ(R[f"test/cam/{arm}_best_s{s}"]).mean()) for s in ps} for arm in ARMS},
            "aug-base": ab, "aug-start": as_, "base-start": bs, "A4": bool(ab["pooled"]["lo"] > 0 and as_["pooled"]["lo"] > 0),
            "failure": {"start": fail("start", range(3)), "aug": fail("aug_best", ps), "base": fail("base_best", ps)},
            "retention": {"start": ret("clean", "start", range(3)), "aug": ret("clean_age", "aug_best", ps), "base": ret("clean", "base_best", ps)}}


def analyse_b() -> dict:
    """T603b：T603a 的逐情境成敗（種子 0、1）＋本次（種子 2、11）→ 四對的判定、種子間差異與測試集。"""
    import torch

    old = json.loads((DATA / f"{TAG}.json").read_text())
    gs = [g for g in trained_groups(NOW_B) + posthoc_groups(NOW_B) + test_groups() if all(_file(*g, i).exists() for i in range(0, 200, CHUNK))]
    new = {key(g): rows_of(*g) for g in gs}
    R_ = {k: expand(v) for k, v in old["rows"].items()} | new
    ps, p = list(PAIRS), DATA / f"{TAG_B}.json"
    M = json.loads(p.read_text()) if p.exists() else {}
    M |= {"tag": TAG_B, "numpy": np.__version__, "torch": torch.__version__, "gate": GATE, "pairs": PAIRS, "now": ps, "new": list(NOW_B), "late": LATE, "early": EARLY,
          "start_sha": START_SHA, "val": old["val"], "test": [SETS["test"][0], SETS["test"][-1]], "base": old["base"], "info": old["info"], "scripted_cam": old["scripted_cam"],
          "rows": {k: compact(v) for k, v in new.items()}}
    if all(_file(*g, 0).exists() for g in CHECK):
        M["check"] = check_repro()
    if all(key(g) in R_ for g in trained_groups(ps)):
        M["trained"] = T = analyse_trained(R_, ps)
        M["spread"] = {c: spread([q["diff"] for q in T["diff"][c]["pair"]]) for c in ("cam", "clean")}
    if all(key(g) in R_ for g in posthoc_groups(ps)):
        M["posthoc"] = analyse_posthoc(R_, ps)
    if all(key(g) in R_ for g in test_groups()):
        M["test_set"] = analyse_test(R_)
    M["train"] = old["train"] | train_info()
    M = json.loads(json.dumps(M, default=float))
    p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    return M


def train_info() -> dict:
    logs = {f"{arm}/s{s}": B.read_log(DIR / arm, f"hist_s{s}") for arm in ARMS for s in PAIRS}
    return {k: {q: v["sessions"][0][q] for q in ("t1", "wall_s", "step_ms", "evals", "eval_s", "demo", "ent_coef", "started_utc", "cpu")}
            | {"best": {q: v["best"][q] for q in ("timesteps", "success_rate", "return_mean")}, "init_from": v["init_from"],
               "curve": [[c["timesteps"], c["success_rate"], c["return_mean"]] for c in v["curve"]]}
            for k, v in logs.items() if v and v["sessions"]}


def groups_ready() -> list[tuple]:
    return [g for g in BASE + trained_groups() + posthoc_groups() if all(_file(*g, i).exists() for i in range(0, 200, CHUNK))]


def analyse() -> dict:
    import torch

    gs = groups_ready()
    R_ = {key(g): rows_of(*g) for g in gs}
    p = DATA / f"{TAG}.json"
    M = json.loads(p.read_text()) if p.exists() else {}
    M |= {"tag": TAG, "numpy": np.__version__, "torch": torch.__version__, "gate": GATE, "pairs": PAIRS, "now": list(NOW), "late": LATE, "early": EARLY,
          "start_sha": START_SHA, "val": [SETS["val"][0], SETS["val"][-1]], "rows": {k: compact(v) for k, v in R_.items()}, "base": analyse_base(R_),
          "scripted_cam": float(succ(R_["val/cam/scripted_s0"]).mean())}
    if all((CACHE / f"info_{s}_{i}.npz").exists() for s in range(3) for i in range(0, 200, CHUNK)):
        M["info"] = info_analysis()
    if all(key(g) in R_ for g in trained_groups()):
        M["trained"] = analyse_trained(R_, list(NOW))
    if all(key(g) in R_ for g in posthoc_groups()):
        M["posthoc"] = analyse_posthoc(R_, list(NOW))
    M["train"] = {k: v for k, v in train_info().items() if int(k.split("/s")[1]) in NOW}
    M = json.loads(json.dumps(M, default=float))
    p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    return M


def main():
    ap = argparse.ArgumentParser()
    for k in ("base", "info", "check", "train", "eval", "posthoc", "test", "analyse"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--part", choices=("a", "b"), default="a", help="a＝T603a（種子 0、1）；b＝T603b（種子 2、11，四對判定）")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    parts, now = range(0, 200, CHUNK), NOW if a.part == "a" else NOW_B
    if a.check:
        F.pool(eval_job, [(*g, 0) for g in CHECK], a.procs)
        print(check_repro())
    if a.base:
        F.pool(eval_job, [(*g, i) for g in BASE for i in parts], a.procs)
    if a.info:
        F.pool(info_job, [(s, i) for s in range(3) for i in parts], a.procs)
    if a.train:
        for r in F.pool(train_job, [(arm, s) for s in now for arm in ARMS], 4):
            print(r)
    if a.eval:
        F.pool(eval_job, [(*g, i) for g in trained_groups(now) for i in parts], a.procs)
    if a.posthoc:
        F.pool(eval_job, [(*g, i) for g in posthoc_groups(now) for i in parts], a.procs)
    if a.test:
        F.pool(eval_job, [(*g, i) for g in test_groups() for i in parts], a.procs)
    if a.analyse:
        M = analyse() if a.part == "a" else analyse_b()
        for k in ("base", "info", "trained", "posthoc", "scripted_cam") if a.part == "a" else ("check", "trained", "spread", "posthoc", "test_set"):
            print(k, json.dumps(M.get(k), ensure_ascii=False))


if __name__ == "__main__":
    main()
