"""T605：學習式失敗偵測器 vs T208b 門檻法——同一平台、同一批回合、同一誤報預算。

資料（都是 T208b 的 2 策略 × 6 條件，`detect.run_detect_episode`）：
  train  種子 0–99（T208b 的校正種子；T208b 只用標稱條件，這裡加上 5 種故障）  1200 回合
  test   種子 1000–1199（T208b／T207 的測試情境）                                2400 回合
  shift  修正後的模型（F011a：rotor=1.0、finger_vmax=0.15），腳本策略，測試種子   1200 回合

設計（以下在看測試種子的任何結果之前提交）
  超參數：只用訓練種子的 5 折 CV（以種子分組）挑選，試過 LR C ∈ {0.01, 0.1, 1}；GBT（葉數 15／200 棵／0.08）、（31／200／0.08）、
  （15／400／0.04）；CNN 10／20 輪。事件的允許提早量 ε（grasp、slip 0.25 s，collision 0.10 s）在跑 CV 之前訂定。
  誤報預算 α_k：T208b 門檻法在訓練回合上的誤報率（嚴格時序定義，分母為全部回合），每一類各自一個。
  門檻：各偵測器在訓練回合（學習法用 OOF 分數）誤報率 ≤ α_k 的最低門檻，原樣用到測試種子。
  門檻法對照：t208b（原值，只用標稱回合校正）、tuned（同一批含故障的訓練回合、同一預算下重新調整）、
    phase（碰撞門檻依張開／閉合中／持握分段）、drive（夾爪驅動器出力的 Coulomb 規則，屬特徵集 B）。
  主要模型：特徵集 A（與 T208b 相同的感測器）下，三類平均 OOF pAUC（誤報率 0–10 %）最高的模型，3 個訓練種子的 logit 平均。

判準（測試種子，配對差以情境種子為群集的拔靴區間；三類各比一次，信賴水準用 1 − 0.05/3）
  P1 較好：主要模型 − t208b 的命中率差區間下界 > 0，且誤報率差區間上界 ≤ +2 個百分點。
  P2 相當：不符合 P1，但命中率差區間下界 ≥ −2 個百分點且誤報率差區間上界 ≤ +2 個百分點。其餘為「無法判定」或較差（上界 < 0）。
  P3 來自學習還是重新調整：對 tuned 重做 P1。只勝 t208b 而不勝 tuned，就不能歸功於學習。
  P4 泛化（描述）：訓練時拿掉一種故障、只用一種策略訓練、換到修正後的模型，各自與 t208b 比較。
  採用規則：某一類要 P1 與 P3 都成立，而且拿掉一種故障重訓後，在事件數 ≥ 20 的每一種被拿掉的故障上命中率點估計都不低於 t208b，才建議改用學習式。

PYTHONPATH=.:scripts python3 scripts/t605_report.py --collect train|test|shift   # 4 行程；快取 data/t605_runs/（不入庫）
PYTHONPATH=.:scripts python3 scripts/t605_report.py --cv                          # 交叉驗證、門檻、主要模型
PYTHONPATH=.:scripts python3 scripts/t605_report.py --test                        # 測試與泛化
PYTHONPATH=.:scripts python3 scripts/t605_report.py --explore                     # 看到測試結果後加做的診斷
PYTHONPATH=.:scripts python3 scripts/t605_report.py --export                      # 課程資料集、線上運算時間
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402
import t208b_report as T8  # noqa: E402

from sixaxis import compare as C  # noqa: E402
from sixaxis import detect as D  # noqa: E402
from sixaxis import learndetect as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
TAG = "2026-12-30_T605"
CACHE = Path(os.environ.get("T605_CACHE", ROOT / "data" / "t605_runs"))
SETS = {"train": range(0, 100), "test": range(1000, 1200), "shift": range(1000, 1200)}
SHIFT_KW = {"rotor": 1.0, "finger_vmax": 0.15}
# 每個行程連續執行的回合數。障礙物條件的結果與分塊有關（障礙物在重設之後才建立，物體順序受前一回合影響），
# 所以測試集沿用 T208b 的 50，才能與 T208b 的 2400 回合逐回合相同。
CHUNK = {"train": 10, "test": T8.CHUNK, "shift": 10}
META = ("seed", "fault", "policy", "level", "fault_fired", "t_fault", "success", "gt", "t_gt", "alarm", "t_alarm",
        "obj_contact", "rho_col", "max_rc")


def t208b() -> dict:
    return json.loads((DATA / f"{T8.TAG}.json").read_text())


# ---------------------------------------------------------------------- 收集
def _collect(args):
    import torch

    torch.set_num_threads(1)
    which, name, fault, seeds, th, e_sat = args
    env, pol = C.make("place", name, **(SHIFT_KW if which == "shift" else {}))
    cfg = D.DetectorConfig(th=np.asarray(th))
    mon = D.FailureMonitor(env, cfg)
    tap = L.SignalTap(mon)
    gt = D.GroundTruth(env, cfg, e_sat=e_sat)
    f = D.Fault(env, fault)
    meta, arr = [], []
    for s in seeds:
        tap.reset(s)
        r = D.run_detect_episode(env, pol, s, f, mon, gt)
        r["policy"] = name
        a = tap.arrays()
        assert len(a["sig"]) == L.DEC * len(a["frames"]) == L.DEC * len(a["thr"])
        meta.append({k: r[k] for k in META})
        arr.append(a)
    f.close()
    env.close()
    return meta, arr


def collect(which: str, procs: int = 4) -> None:
    cal = t208b()["calib"]
    pols = T8.POLICIES if which != "shift" else ["scripted"]
    seeds = list(SETS[which])
    c = CHUNK[which]
    jobs = [(which, n, f, seeds[i:i + c], cal["th"], cal["e_sat"]) for i in range(0, len(seeds), c) for n in pols for f in D.FAULTS]
    t0 = time.time()
    meta, arr = [], []
    with get_context("spawn").Pool(procs) as p:
        for k, (m, a) in enumerate(p.imap(_collect, jobs)):
            meta += m
            arr += a
            if k % 4 == 3:
                print(which, len(meta), f"{time.time() - t0:.0f}s", flush=True)
    store(which, meta, arr, time.time() - t0)


def store(which: str, meta: list, arr: list, wall: float) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    start = np.r_[0, np.cumsum([len(a["frames"]) for a in arr])]
    np.savez(CACHE / f"{which}.npz", start=start, **{k: np.concatenate([a[k] for a in arr]) for k in ("frames", "thr", "sig")})
    (CACHE / f"{which}.json").write_text(json.dumps({"meta": meta, "wall_s": wall, "numpy": np.__version__}, default=float))
    print("done", which, len(meta), f"{wall:.0f}s")


def save(**kw) -> None:
    f = DATA / f"{TAG}.json"
    M = json.loads(f.read_text()) if f.exists() else {}
    M.update(kw)
    f.write_text(json.dumps(M, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x), ensure_ascii=False))
    print("wrote", f, list(kw))


def load(which: str, sig: bool = True) -> L.Episodes:
    z = np.load(CACHE / f"{which}.npz")
    M = json.loads((CACHE / f"{which}.json").read_text())
    F, S = z["frames"], z["sig"]
    j = L.SIG.index("fz")  # 夾限（與 `SignalTap.frame` 相同；對已夾限的資料不改變任何值）
    S[:, j] = np.clip(S[:, j], -L.FZ_MAX, L.FZ_MAX)
    F[:, L._I["fz"]] = S[:, j].reshape(-1, L.N_SUB // L.DEC).astype(float).mean(1)
    return L.Episodes(M["meta"], F, z["thr"], z["start"], S if sig else None)


# ---------------------------------------------------------------------- 門檻法（只用訓練回合選參數）
def phase_scores(ep: L.Episodes, s) -> np.ndarray:
    """分階段碰撞門檻：張開／閉合中（尚未判定夾到）／持握，各自的倍率 s（統計量 ρ/s > 1 即報警）。"""
    i = {n: k for k, n in enumerate(L.FRAME)}
    grip, hold = ep.frames[:, i["grip"]] > 0, ep.frames[:, i["hold"]] > 0
    return ep.thr[:, 0].astype(float) / np.where(hold, s[2], np.where(grip, s[1], s[0]))


def tune_thresholds(ep: L.Episodes, alpha: dict) -> dict:
    """同一批訓練回合、同一誤報預算下重新調整門檻法的參數（最大命中率；同分取誤報較低者）。"""
    out = {}
    for k in ("grasp", "collision"):
        sc = ep.scores(k, L.threshold_scores(ep, k))
        out[k] = {"s": L.match_threshold(sc, alpha[k])}
    best = None
    for r in np.round(np.geomspace(1 / 8, 128, 41), 4):  # 兩個判據的相對權重；整體尺度由 match_threshold 決定
        sc = ep.scores("slip", L.threshold_scores(ep, "slip", a_w=r))
        t = L.match_threshold(sc, alpha["slip"])
        q = L.rates(L.outcomes(sc, t))
        if best is None or (q["tpr"], -q["fpr"]) > best[0]:
            best = ((q["tpr"], -q["fpr"]), float(r), t)
    out["slip"] = {"a_w": best[1], "s": best[2]}
    best = None
    g = np.round(np.geomspace(0.25, 8, 11), 4)
    for s0 in g:  # 三個階段的比例掃描（s_hold 固定 1，整體尺度由 match_threshold 決定）
        for s1 in g:
            sc = ep.scores("collision", phase_scores(ep, (s0, s1, 1.0)))
            t = L.match_threshold(sc, alpha["collision"])
            q = L.rates(L.outcomes(sc, t))
            if best is None or (q["tpr"], -q["fpr"]) > best[0]:
                best = ((q["tpr"], -q["fpr"]), [float(s0), float(s1), 1.0], t)
    out["collision_phase"] = {"scale": best[1], "s": best[2]}
    sc = ep.scores("slip", L.drive_rule(ep))
    out["slip_drive"] = {"s": L.match_threshold(sc, alpha["slip"])}
    return out


def rule_scores(ep: L.Episodes, T: dict) -> dict:
    """各門檻法的 (分數, 門檻)：T208b 原值、同預算重新調整、分階段（碰撞）、驅動器出力規則（滑落，特徵集 B）。"""
    out = {k: {"t208b": (L.threshold_scores(ep, k), 1.0)} for k in L.KINDS}
    for k in ("grasp", "collision"):
        out[k]["tuned"] = (L.threshold_scores(ep, k), T[k]["s"])
    out["slip"]["tuned"] = (L.threshold_scores(ep, "slip", a_w=T["slip"]["a_w"]), T["slip"]["s"])
    out["collision"]["phase"] = (phase_scores(ep, T["collision_phase"]["scale"]), T["collision_phase"]["s"])
    out["slip"]["drive"] = (L.drive_rule(ep), T["slip_drive"]["s"])
    return out


# ---------------------------------------------------------------------- 交叉驗證
_EP: dict = {}


def _init(names):
    import torch

    torch.set_num_threads(1)
    for n in names:
        _EP[n] = load(n)
        _EP[n].features()


def _oof(job):
    name, kw, j = job
    ep = _EP["train"]
    t0 = time.time()
    i, s = L.oof_fold(ep, L.folds(ep), j, name, **kw)
    return job, i, s, time.time() - t0


def _pool(names, procs=4):
    return get_context("spawn").Pool(procs, initializer=_init, initargs=(names,))


def cv(models: list, procs: int = 4) -> dict:
    """models＝[(標籤, 模型名, [各種子的參數])] → {標籤: {kind: 種子平均的 OOF 分數}, …}（各種子分數也保留）。"""
    N = int(load("train", sig=False).start[-1])
    jobs = [(name, kw, j) for _, name, kws in models for kw in kws for j in range(5)]
    got, sec = {}, {}
    with _pool(["train"], procs) as p:
        for (name, kw, _), i, s, dt in p.imap_unordered(_oof, jobs):
            key = (name, json.dumps(kw, sort_keys=True))
            d = got.setdefault(key, {k: np.full(N, np.nan) for k in s})
            for k, v in s.items():
                d[k][i] = v
            sec[key] = sec.get(key, 0.0) + dt
    out = {}
    for lab, name, kws in models:
        ks = [(name, json.dumps(kw, sort_keys=True)) for kw in kws]
        out[lab] = {"seeds": [got[k] for k in ks], "cpu_s": sum(sec[k] for k in ks),
                    "mean": {k: np.mean([got[q][k] for q in ks], axis=0) for k in L.KINDS}}
    return out


# ---------------------------------------------------------------------- 正式流程
SEEDS = (0, 1, 2)
LAB = {f"{m}_{f}": (m, [{"feats": f, "seed": s} for s in (SEEDS if m != "lr" else (0,))]) for f in "AB" for m in ("lr", "gbt", "cnn")}


def run_cv(procs: int = 4) -> dict:
    """訓練種子的 5 折交叉驗證：每個模型的 OOF pAUC、門檻（誤報預算＝T208b 門檻法在同一批回合的誤報率）、主要模型。"""
    t0 = time.time()
    ep = load("train", sig=False)
    alpha = {k: L.rates(L.outcomes(ep.scores(k, L.threshold_scores(ep, k)), 1.0))["fpr"] for k in L.KINDS}
    T = tune_thresholds(ep, alpha)
    o = cv([(lab, m, kws) for lab, (m, kws) in LAB.items()], procs)
    out = {"alpha": alpha, "tuned": T, "rules": {}, "models": {}, "eps": L.EPS, "hp": {"lr": {"C": L.LR().C}, "gbt": L.GBT_HP, "cnn": L.CNN_HP},
           "n_ep": len(ep), "n_step": int(ep.start[-1]), "wall_s": 0.0}
    for k, d in rule_scores(ep, T).items():
        out["rules"][k] = {n: {"thr": t, "pauc": L.pauc(ep.scores(k, s)), **L.rates(L.outcomes(ep.scores(k, s), t))} for n, (s, t) in d.items()}
    for lab, r in o.items():
        q = out["models"][lab] = {"cpu_s": r["cpu_s"]}
        for k in L.KINDS:
            one = [ep.scores(k, s[k]) for s in r["seeds"]]
            ens = ep.scores(k, r["mean"][k])
            t = L.match_threshold(ens, alpha[k])
            q[k] = {"thr": t, "pauc": L.pauc(ens), **L.rates(L.outcomes(ens, t)), "thr_seed": [L.match_threshold(x, alpha[k]) for x in one],
                    "pauc_seed": [L.pauc(x) for x in one]}
    m = {n: float(np.mean([out["models"][n + "_A"][k]["pauc"] for k in L.KINDS])) for n in ("lr", "gbt", "cnn")}
    out["mean_pauc_A"], out["primary"] = m, max(m, key=m.get)
    out["wall_s"] = time.time() - t0
    np.savez_compressed(CACHE / "oof.npz", **{f"{lab}_{k}": r["mean"][k] for lab, r in o.items() for k in L.KINDS})
    return out


def retune() -> dict:
    """只重算門檻法的調整（不重訓模型）：更新 JSON cv 段的 tuned 與 rules。"""
    c = json.loads((DATA / f"{TAG}.json").read_text())["cv"]
    ep = load("train", sig=False)
    c["tuned"] = tune_thresholds(ep, c["alpha"])
    for k, d in rule_scores(ep, c["tuned"]).items():
        c["rules"][k] = {n: {"thr": t, "pauc": L.pauc(ep.scores(k, s)), **L.rates(L.outcomes(ep.scores(k, s), t))} for n, (s, t) in d.items()}
    return c


def _fit_score(job):
    """在 train 的子集上訓練，回傳在各資料集子集上的分數。job＝(標籤, 模型名, 參數, 訓練篩選, [資料集])。"""
    tag, name, kw, sel, sets, kinds = job
    ep = _EP["train"]
    if sel is not None:
        ep = ep.subset(_select(ep, sel))
    t0 = time.time()
    m = L.MODELS[name](**kw).fit(ep, kinds)
    dt = time.time() - t0
    return tag, {s: m.score(_EP[s]) for s in sets}, dt, len(ep)


def _select(ep, sel) -> np.ndarray:
    kind, v = sel
    if kind == "seeds":
        return np.isin(ep.col("seed"), v)
    return ep.col(kind) != v if kind == "fault" else ep.col(kind) == v


def _oof_sel(job):
    """訓練子集 sel 內第 j 折的 OOF 分數（重新選門檻用）。"""
    tag, name, kw, sel, j = job
    ep = _EP["train"].subset(_select(_EP["train"], sel))
    i, s = L.oof_fold(ep, L.folds(ep), j, name, **kw)
    return tag, i, s


def _permute(job):
    """把一組特徵在測試控制步之間打亂後的 pAUC（重新配對＝保留邊際分布、打斷與標籤的關係）。"""
    group, feats, rep = job
    ep = _EP["test"]
    if (feats, "m") not in _EP:
        _EP[feats, "m"] = [L.MODELS[_EP["primary"]](feats=feats, seed=s, **_EP["hp"]).fit(_EP["train"]) for s in SEEDS[:1]]
    X = ep.features()
    if group:
        X = X.copy()
        j = [L.FEATS_B.index(f) for f in L.GROUPS[group]]
        X[:, j] = X[np.random.default_rng([605, rep]).permutation(len(X))][:, j]
    s = [m.score(ep, X) for m in _EP[feats, "m"]]
    return job, {k: L.pauc(ep.scores(k, np.mean([x[k] for x in s], 0))) for k in L.KINDS}


def _init_perm(primary):
    _init(["train", "test"])
    _EP["primary"], _EP["hp"] = primary, {}


def summarize(ep: L.Episodes, k: str, s: np.ndarray, thr: float, base: dict | None = None) -> dict:
    """一個偵測器在一批回合上的全部指標；base＝對照偵測器的 outcomes（配對差以種子為群集）。"""
    sc = ep.scores(k, s)
    o = L.outcomes(sc, thr)
    pol, fl, ok = ep.col("policy"), ep.col("fault"), ep.col("success").astype(bool)

    def part(m):
        return L.rates({q: v[m] for q, v in o.items()})

    d = o["t_a"][o["hit"]] - sc.t_e[o["hit"]]
    te = np.where(np.isfinite(sc.t_e), sc.t_e, 0.0)
    out = {**L.rates(o), "thr": float(thr), "pauc": L.pauc(sc), "legacy": L.rates(L.outcomes(sc, thr, False), False),
           "policy": {p: part(pol == p) for p in sorted(set(pol))},
           "fault": {f"{p}|{f}": part((pol == p) & (fl == f)) for p in sorted(set(pol)) for f in D.FAULTS},
           "failed": part(~ok), "benign": part(ok),
           "n_early": int((o["false"] & o["event"]).sum()), "n_noevent": int((o["false"] & ~o["event"]).sum()),
           "delay": {"med": float(np.median(d)), "p95": float(np.percentile(d, 95)), "n_neg": int((d < -1e-9).sum())} if len(d) else None,
           "hit_05": int((o["hit"] & (o["t_a"] <= te + 0.5 + 1e-9)).sum())}
    if base is not None:
        out["vs"] = {}
        for n, b in base.items():
            r = L.boot_diff(b, o, ep.col("seed"))
            r["adj"] = L.boot_diff(b, o, ep.col("seed"), conf=1 - 0.05 / 3)
            both = b["hit"] & o["hit"]
            dd = o["t_a"][both] - b["t_a"][both]
            r["delay_diff"] = {"med": float(np.median(dd)), "mean": float(np.mean(dd)), "n": int(both.sum()),
                               "earlier": int((dd < -1e-9).sum()), "later": int((dd > 1e-9).sum())} if both.any() else None
            r["failed"] = L.boot_diff({q: v[~ok] for q, v in b.items()}, {q: v[~ok] for q, v in o.items()}, ep.col("seed")[~ok])["tpr"]
            out["vs"][n] = r
    return out


def curve(ep, k, s) -> dict:
    c = L.roc(ep.scores(k, s), 200)
    m = c["fpr"] <= 0.3
    return {"fpr": np.round(c["fpr"][m], 5).tolist(), "tpr": np.round(c["tpr"][m], 5).tolist()}


def run_test(procs: int = 4) -> dict:
    """在測試種子與修正後的模型上評估；門檻與主要模型只取自 cv 段。"""
    t0 = time.time()
    cvj = json.loads((DATA / f"{TAG}.json").read_text())["cv"]
    pri = cvj["primary"]
    sets = ["test", "shift"]
    EP = {n: load(n, sig=False) for n in ("train", *sets)}
    jobs = [((lab, i), m, kw, None, sets, L.KINDS) for lab, (m, kws) in LAB.items() for i, kw in enumerate(kws)]
    faults = [f for f in D.FAULTS if f != "none"]
    sels = {**{f"lofo|{f}": ("fault", f) for f in faults}, **{f"only|{p}": ("policy", p) for p in T8.POLICIES}}
    kws = LAB[pri + "_A"][1]
    jobs += [((t, i), pri, kw, sel, ["test"], L.KINDS) for t, sel in sels.items() for i, kw in enumerate(kws)]
    rng = np.random.default_rng(6053)
    lc = {(n, r): sorted(rng.choice(100, n, replace=False).tolist()) for n in (10, 25, 50) for r in range(3)}
    jobs += [((f"lc|{n}", r), pri, kws[0], ("seeds", v), ["test"], L.KINDS) for (n, r), v in lc.items()]
    S, fit_s = {}, {}
    ooj = [(t, pri, kws[0], sel, j) for t, sel in sels.items() for j in range(5)]
    oof = {t: {k: np.zeros(EP["train"].subset(_select(EP["train"], sel)).start[-1]) for k in L.KINDS} for t, sel in sels.items()}
    with _pool(["train", *sets], procs) as p:
        r1 = p.imap_unordered(_fit_score, jobs)
        r2 = p.imap_unordered(_oof_sel, ooj)
        for tag, sc, dt, _ in r1:
            S[tag], fit_s[tag] = sc, dt
        for t, i, s in r2:
            for k, v in s.items():
                oof[t][k][i] = v
    print("fits", f"{time.time() - t0:.0f}s", flush=True)
    out = {"primary": pri, "fit_s": {lab: float(np.mean([v for (n, _), v in fit_s.items() if n == lab])) for lab in LAB}}
    ens = {}
    for st in sets:
        ep = EP[st]
        rs = rule_scores(ep, cvj["tuned"])
        res = out[st] = {"n_ep": len(ep)}
        for k in L.KINDS:
            b = {n: L.outcomes(ep.scores(k, rs[k][n][0]), rs[k][n][1]) for n in ("t208b", "tuned")}
            r = res[k] = {n: summarize(ep, k, s, t, None if n == "t208b" else {"t208b": b["t208b"]}) for n, (s, t) in rs[k].items()}
            cv_ = {n: curve(ep, k, s) for n, (s, _) in rs[k].items()}
            for lab, (_, ks) in LAB.items():
                e = ens[st, lab, k] = np.mean([S[lab, i][st][k] for i in range(len(ks))], 0)
                r[lab] = summarize(ep, k, e, cvj["models"][lab][k]["thr"], b)
                r[lab]["seeds"] = [{**L.rates(L.outcomes(ep.scores(k, S[lab, i][st][k]), cvj["models"][lab][k]["thr_seed"][i])),
                                    "pauc": L.pauc(ep.scores(k, S[lab, i][st][k]))} for i in range(len(ks))]
                cv_[lab] = curve(ep, k, e)
            r["roc"] = cv_
    ep, G = EP["test"], {}
    for t, sel in sels.items():
        m = ep.col(sel[0]) == sel[1] if t.startswith("lofo") else ep.col("policy") != sel[1]
        sub, tr = ep.subset(m), EP["train"].subset(_select(EP["train"], sel))
        rs = rule_scores(sub, cvj["tuned"])
        G[t] = {}
        for k in L.KINDS:
            thr = L.match_threshold(tr.scores(k, oof[t][k]), cvj["alpha"][k])
            row = np.repeat(m, np.diff(ep.start))
            e = np.mean([S[t, i]["test"][k] for i in range(len(kws))], 0)[row]
            b = {"t208b": L.outcomes(sub.scores(k, rs[k]["t208b"][0]), 1.0)}
            G[t][k] = {"t208b": summarize(sub, k, rs[k]["t208b"][0], 1.0), "reduced": summarize(sub, k, e, thr, b),
                       "full": summarize(sub, k, ens["test", pri + "_A", k][row], cvj["models"][pri + "_A"][k]["thr"], b)}
    out["general"] = G
    out["learning_curve"] = {k: {n: [L.pauc(ep.scores(k, S[f"lc|{n}", r]["test"][k])) for r in range(3)] for n in (10, 25, 50)} | {
        100: [L.pauc(ep.scores(k, S[pri + "_A", i]["test"][k])) for i in range(len(kws))]} for k in L.KINDS}
    out["cases"] = cases(ep, {k: ens["test", pri + "_A", k] for k in L.KINDS}, cvj, pri + "_A")
    np.savez_compressed(CACHE / "test_scores.npz", **{f"{st}|{lab}|{k}": v for (st, lab, k), v in ens.items()})
    if pri != "cnn":
        pj = [(g, f, r) for f in "AB" for g in (None, *L.GROUPS) for r in range(3)
              if not (g is None and r) and not (f == "A" and g == "夾爪驅動器出力")]
        with get_context("spawn").Pool(procs, initializer=_init_perm, initargs=(pri,)) as p:
            pr = p.map(_permute, pj, chunksize=1)
        base = {f: v for (g, f, _), v in pr if g is None}
        out["importance"] = {f: {"base": base[f], "drop": {g: {k: [base[f][k] - v[k] for (gg, ff, _), v in pr if gg == g and ff == f]
                                                             for k in L.KINDS} for g in L.GROUPS if not (f == "A" and g == "夾爪驅動器出力")}}
                             for f in "AB"}
    out["wall_s"] = time.time() - t0
    return out


def cases(ep, scores: dict, cvj: dict, lab: str) -> dict:
    """主要模型的漏報與誤報逐回合清單（同一回合 T208b 的結果並列）。"""
    out = {}
    for k, s in scores.items():
        o = L.outcomes(ep.scores(k, s), cvj["models"][lab][k]["thr"])
        b = L.outcomes(ep.scores(k, L.threshold_scores(ep, k)), 1.0)
        te = ep.t_e(k)
        out[k] = [{"type": "miss" if o["event"][i] and not o["hit"][i] and not o["false"][i] else "early" if o["event"][i] else "false",
                   **{q: ep.meta[i][q] for q in ("policy", "fault", "seed", "level", "success")}, "t_e": float(te[i]) if np.isfinite(te[i]) else None,
                   "t_a": float(o["t_a"][i]) if np.isfinite(o["t_a"][i]) else None, "t208b_hit": bool(b["hit"][i]), "t208b_false": bool(b["false"][i])}
                  for i in np.flatnonzero(o["false"] | (o["event"] & ~o["hit"]))]
    return out


# ---------------------------------------------------------------------- 看到測試結果之後加做的探索
ADAPT = (10, 25, 50)
F_MIN = 0.2 * D.G / (2 * 0.8)


def _explore_job(job):
    """job＝("swap", 種子) 或 ("adapt", n, j)：前者把新模型資料的一組特徵換成原模型同情境的值；後者以 train＋新模型 n 個種子訓練。"""
    import torch

    torch.set_num_threads(1)
    pri, sh, te = _EP["primary"], _EP["shift"], _EP["test"]
    if job[0] == "swap":
        m = L.MODELS[pri](seed=job[1]).fit(_EP["train"], ("slip",))
        ix = {(q["policy"], q["fault"], q["seed"]): i for i, q in enumerate(te.meta)}
        k = np.concatenate([te.start[i] + np.minimum(np.arange(n), te.start[i + 1] - te.start[i] - 1)
                            for i, n in ((ix[q["policy"], q["fault"], q["seed"]], n) for q, n in zip(sh.meta, np.diff(sh.start), strict=True))])
        X, Y = sh.features(), te.features()[k]
        out = {"none": m.score(sh, X)["slip"]}
        for g, fs in L.GROUPS.items():
            Z = X.copy()
            c = [L.FEATS_B.index(f) for f in fs]
            Z[:, c] = Y[:, c]
            out[g] = m.score(sh, Z)["slip"]
        return job, out
    _, n, j = job
    ep = L.concat([_EP["train"], sh.subset(sh.col("seed") < 1000 + n)])
    if j < 0:
        return job, L.MODELS[pri](seed=0).fit(ep, ("slip",)).score(sh)["slip"]
    return job, L.oof_fold(ep, L.folds(ep), j, pri, ("slip",))


def _init_explore(primary):
    _init(["train", "test", "shift"])
    _EP["primary"] = primary


def residual_shift(sh, te, o, f) -> dict:
    """新模型閉合後 0.45 s 內的誤報當下，特徵與「原模型同情境、同一個閉合後時間」的中位數比較。"""
    ix = {(q["policy"], q["fault"], q["seed"]): i for i, q in enumerate(te.meta)}
    a, b, tc, m = [], [], L._I["tc"], 0
    for i in f:
        k = sh.start[i] + int(round(o["t_a"][i] / L.DT_C)) - 1
        q = sh.meta[i]
        n = ix[q["policy"], q["fault"], q["seed"]]
        j = np.flatnonzero(np.abs(te.frames[te.start[n]:te.start[n + 1], tc] - sh.frames[k, tc]) < 0.01)
        if sh.frames[k, tc] <= 0.45 and len(j):
            a.append(sh.features()[k])
            b.append(te.features()[te.start[n] + j[0]])
            m += 1
    a, b = np.median(a, 0), np.median(b, 0)
    return {"n_pair": m,
            "median": {n: [float(b[L.FEATS_B.index(n)]), float(a[L.FEATS_B.index(n)])] for n in ("fz", "load", "pk2", "pk_all", "pk_all_max", "w_rel")}}


def explore(procs: int = 4) -> dict:
    M = json.loads((DATA / f"{TAG}.json").read_text())
    pri = M["test"]["primary"]
    lab, a, thr = pri + "_A", M["cv"]["alpha"]["slip"], M["cv"]["models"][pri + "_A"]["slip"]["thr"]
    Z = np.load(CACHE / "test_scores.npz")
    te, sh, tr = (load(n, sig=False) for n in ("test", "shift", "train"))
    out = {}
    # 1. 夾持力下降但沒有滑落的回合：學到的是滑落，還是夾持力下降本身？
    o = L.outcomes(te.scores("slip", Z[f"test|{lab}|slip"]), thr)
    pol, fl = te.col("policy"), te.col("fault")
    fired = np.array([m["t_fault"] is not None for m in te.meta]) & (fl == "slip")
    r = np.array([np.nan if m["level"] is None else m["level"] / F_MIN for m in te.meta])
    b = [0, 0.8, 1.0, 1.25, 1.6, 2.5, 5]
    out["force_drop"] = [{"policy": p, "lo": lo, "hi": hi, "n_event": int((q & o["event"]).sum()), "alarm_event": int((q & o["event"] & np.isfinite(o["t_a"])).sum()),
                          "n_none": int((q & ~o["event"]).sum()), "alarm_none": int((q & o["false"] & ~o["event"]).sum())}
                         for p in T8.POLICIES for lo, hi in zip(b[:-1], b[1:], strict=True) for q in [fired & (pol == p) & (r >= lo) & (r < hi)]]
    # 2. 新模型上的誤報發生在何時、由哪一組特徵造成；3. 加入新模型的回合後是否恢復
    jobs = [("swap", s) for s in SEEDS] + [("adapt", n, j) for n in ADAPT for j in range(-1, 5)]
    with get_context("spawn").Pool(procs, initializer=_init_explore, initargs=(pri,)) as p:
        res = dict(p.map(_explore_job, jobs, chunksize=1))
    os_ = L.outcomes(sh.scores("slip", Z[f"shift|{lab}|slip"]), thr)
    f = np.flatnonzero(os_["false"])
    tc = np.array([sh.frames[sh.start[i] + int(round(os_["t_a"][i] / L.DT_C)) - 1, L._I["tc"]] for i in f])
    out["shift_false"] = {"n": len(f), "tc_le_04": int((tc <= 0.4 + 1e-6).sum()), "tc_med": float(np.median(tc)), **residual_shift(sh, te, os_, f)}
    out["swap"] = {g: L.rates(L.outcomes(sh.scores("slip", np.mean([res["swap", s][g] for s in SEEDS], 0)), thr)) for g in res["swap", 0]}
    late = sh.col("seed") >= 1050
    row = np.repeat(late, np.diff(sh.start))
    sub, cal = sh.subset(late), sh.subset(~late)
    s0 = Z[f"shift|{lab}|slip"]
    ad = out["adapt"] = {"n_ep": len(sub)}
    ad["t208b"] = L.rates(L.outcomes(sub.scores("slip", L.threshold_scores(sub, "slip")), 1.0))
    ad["0"] = L.rates(L.outcomes(sub.scores("slip", s0[row]), thr))
    t = L.match_threshold(cal.scores("slip", s0[~row]), a)
    ad["recal"] = {**L.rates(L.outcomes(sub.scores("slip", s0[row]), t)), "thr": t}
    for n in ADAPT:
        ep = L.concat([tr, sh.subset(sh.col("seed") < 1000 + n)])
        q = np.zeros(ep.start[-1])
        for j in range(5):
            i, v = res["adapt", n, j]
            q[i] = v["slip"]
        t = L.match_threshold(ep.scores("slip", q), a)
        ad[str(n)] = {**L.rates(L.outcomes(sub.scores("slip", res["adapt", n, -1][row]), t)), "thr": t}
    return out


def timing(n: int = 300) -> dict:
    """線上每個控制步的運算時間（單核、單一訓練種子）：特徵計算、各模型單筆推論；另量資料集檔重訓是否得到同樣的結果。"""
    import torch

    torch.set_num_threads(1)
    tr, te = load("train"), load("test")
    a, b = te.start[0], te.start[1]
    one = L.Episodes([{}], te.frames[a:b], te.thr[a:b], np.array([0, b - a]), te.sig[a * 5:b * 5])
    X = L.window_features(one.frames)
    last = L.Episodes([{}], one.frames[-1:], one.thr[-1:], np.array([0, 1]), one.sig[-5:])
    out = {}

    def ms(fn):
        t = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            t.append(1e3 * (time.perf_counter() - t0))
        return float(np.median(t))

    out["features_ms"] = ms(lambda: L.window_features(one.frames[-L.K_WIN - 1:]))
    for m in ("lr", "gbt", "cnn"):
        c = L.MODELS[m]().fit(tr)
        out[f"{m}_ms"] = ms(lambda c=c: c.score(last, X[-1:]))
        if m == "cnn":
            out["cnn_params"] = int(sum(q.numel() for q in c.net.parameters()))
    return out


def set_stats() -> dict:
    out = {}
    for n in SETS:
        e = load(n, sig=False)
        out[n] = {"n_ep": len(e), "n_step": int(e.start[-1]), "events": {k: int(np.isfinite(e.t_e(k)).sum()) for k in L.KINDS}}
    return out


def export() -> dict:
    """課程資料集 data/T605_detector_dataset.npz（量化後的控制步訊號），並以它重訓 LR／GBT 核對測試結果。"""
    f = ROOT / "data" / "T605_detector_dataset.npz"
    L.write_dataset(f, {"train": load("train", sig=False), "test": load("test", sig=False)})
    d = L.read_dataset(f)
    cvj = json.loads((DATA / f"{TAG}.json").read_text())["cv"]
    out = {"bytes": f.stat().st_size, "episodes": {k: len(v) for k, v in d.items()}, "steps": {k: int(v.start[-1]) for k, v in d.items()}}
    for m in ("lr", "gbt"):
        ms = [L.MODELS[m](**kw).fit(d["train"]) for kw in LAB[m + "_A"][1]]
        sc = [c.score(d["test"]) for c in ms]
        out[m] = {k: L.rates(L.outcomes(d["test"].scores(k, np.mean([x[k] for x in sc], 0)), cvj["models"][m + "_A"][k]["thr"])) for k in L.KINDS}
    out["t208b"] = {k: L.rates(L.outcomes(d["test"].scores(k, L.threshold_scores(d["test"], k)), 1.0)) for k in L.KINDS}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect", choices=SETS)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--cv", action="store_true", help="交叉驗證與門檻（只用訓練種子）→ JSON 的 cv 段")
    ap.add_argument("--test", action="store_true", help="測試種子與修正後模型的評估（門檻與主要模型取自 cv 段）→ test 段")
    ap.add_argument("--retune", action="store_true", help="只重算門檻法的調整（訓練種子）")
    ap.add_argument("--export", action="store_true", help="匯出課程資料集並以它重訓核對；線上運算時間")
    ap.add_argument("--explore", action="store_true", help="看到測試結果後加做的診斷（夾持力下降、模型轉移）")
    a = ap.parse_args()
    if a.explore:
        save(explore=explore(a.procs))
    if a.collect:
        collect(a.collect, a.procs)
    if a.cv:
        save(cv=run_cv(a.procs))
    if a.retune:
        save(cv=retune())
    if a.test:
        save(test=run_test(a.procs))
    if a.export:
        save(sets=set_stats(), dataset=export(), timing=timing())


if __name__ == "__main__":
    main()
