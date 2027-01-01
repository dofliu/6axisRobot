"""T609 實機驗證協定與資料管線：模擬預期值、樣本數設計與管線驗證。

實機資料要等 Dof 的設備；本腳本回答「資料來了以後，這套分析會不會給出正確的判定」。

判準（2027-01-01，於執行 --mc／--gate／--rehearse 之前提交；--expected 與 --design 屬設計階段）
------------------------------------------------------------------------------------------------
V1 區間涵蓋率：12 個指標在協定樣本數下，蒙地卡羅 1000 次（伺服 500 次）的 95 % 區間涵蓋真值 ≥ 0.92。
   （設計階段試算重複精度約 0.93，所以門檻不是 0.95；名目值與實測值都會列在報告。）
V2 判定錯誤率：真值剛好在容許帶邊緣時，誤判「一致」與誤判「不同」的比例都 ≤ 0.05。
V3 檢定力：真值等於模擬預期時判「一致」的比例 ≥ 0.80；真值為 `DEVIATION` 的偏差時判「不同」≥ 0.80。
V4 資料把關：`FAULTS` 的每一種資料錯誤都被拒絕，且乾淨 session（100 個）沒有任何一個被拒絕。
   `BLIND` 是事先知道抓不到的錯誤，照樣執行並列出，不計入判準。
V5 端到端（PyBullet 物理演練）：
   A（無偏差）：所有指標判「一致」。
   B（注入 9 個已知偏差）：這 9 個指標都判「不同」；沒有注入偏差的兩個（取放成功率；週期預測誤差——
   週期模型用 B 自己量到的 β、c）仍判「一致」；E6D 因 E2 未過關卡而不執行。
   兩個 session 合計，有明確真值的指標至少 8 成落在 95 % 區間內。

用法（需 PYTHONPATH=.；4 行程）：
  python3 scripts/t609_report.py --expected   # 模擬預期值 → docs/realrobot/data/expected.json（約 1 分鐘）
  python3 scripts/t609_report.py --design     # 樣本數與檢定力（約 1 分鐘）
  python3 scripts/t609_report.py --mc         # V1–V3（約 3 分鐘）
  python3 scripts/t609_report.py --gate       # V4（約 2 分鐘）
  python3 scripts/t609_report.py --rehearse   # V5（約 5 分鐘）
  python3 scripts/t609_report.py --analyse    # 彙總 → docs/test-reports/data/2027-01-01_T609.json
快取 data/t609_runs/（不入庫）。
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from sixaxis import realrobot as R
from sixaxis import realtwin as T

TAG = "2027-01-01_T609"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "t609_runs"
DATA = ROOT / "docs" / "test-reports" / "data"
ST = R.Setup()


def pmap(fn, args, chunk=1, procs=4):
    with get_context("spawn").Pool(procs) as p:
        return p.map(fn, args, chunksize=chunk)


class Quiet:
    """沒有雜訊的亂數來源（模擬預期值用）。"""

    def normal(self, loc=0.0, scale=1.0, size=None):
        return 0.0 if size is None else np.zeros(size)


# ---------------------------------------------------------------------- 模擬預期值
def _exp_job(a):
    kind, rb, x = a
    st, tr = R.Setup(robot=rb), T.Truth(sigma_rep=0.0, jig_sigma=0.0, meas_sigma=0.0)
    if kind == "grip":
        r = T.run_grip(st, tr, x * R.f_min_pred(st.grip_mass, tr.mu), Quiet())
        return {"kind": kind, "robot": rb, "ratio": x, **r}
    if kind == "jaw":
        return {"kind": kind, "robot": rb, "offset": x, **T.run_offset(st, tr, x, Quiet())}
    r = T.run_place(st, tr, x[0], x[1], Quiet())
    Tm = sum(s["T"] for s in R.e4_segments(st, *x) if s["T"] is not None)
    return {"kind": kind, "robot": rb, "pred": Tm + 6 * tr.t_over + 0.9, **r}


def expected():
    jobs = []
    for rb in R.ROBOTS:
        jobs += [("grip", rb, round(x, 3)) for x in np.arange(0.90, 1.1501, 0.01)]
        jobs += [("jaw", rb, round(s * x, 2)) for s in (-1, 1) for x in np.arange(14.0, 16.01, 0.25)]
        plan = [R.parse_detail(p["detail"]) for p in R.make_plan(R.Setup(robot=rb)) if p["exp"] == "E4"]
        jobs += [("place", rb, (tuple(d["pick"]), tuple(d["place"]))) for d in plan]
    rows = pmap(_exp_job, jobs, 2)
    sim = {}
    for rb in R.ROBOTS:
        g = sorted(
            (r["ratio"], r["success"], r["slip_mm"]) for r in rows if r["kind"] == "grip" and r["robot"] == rb
        )
        bad = max(x for x, ok, _ in g if not ok)
        kap = (bad + min(x for x, ok, _ in g if x > bad)) / 2
        side = {}
        for s in (-1, 1):
            o = [
                (abs(r["offset"]), r["success"])
                for r in rows
                if r["kind"] == "jaw" and r["robot"] == rb and np.sign(r["offset"]) == s
            ]
            side[s] = (max(x for x, ok in o if ok) + min(x for x, ok in o if not ok)) / 2
        p = [r for r in rows if r["kind"] == "place" and r["robot"] == rb]
        e = np.array([np.hypot(*r["true"]) for r in p])
        cyc = np.array([(r["cycle"] - r["pred"]) / r["pred"] * 100 for r in p])
        sim[rb] = {
            "kappa": float(kap),
            "grip_scan": g,
            "jaw_neg_mm": side[-1],
            "jaw_pos_mm": side[1],
            "jaw_half_mm": (side[-1] + side[1]) / 2,
            "place_err_mean_mm": float(e.mean()),
            "place_err_max_mm": float(e.max()),
            "place_success": [int(sum(r["success"] for r in p)), len(p)],
            "cycle_s": [float(min(r["cycle"] for r in p)), float(max(r["cycle"] for r in p))],
            "cycle_err_pct_max": float(np.abs(cyc).max()),
        }
    e0, k0 = sim["ur5"]["place_err_mean_mm"], sim["ur5"]["kappa"]
    t303 = "../../test-reports/2026-12-07_T303.md"
    m = {
        "rp_mm": dict(
            label="位姿重複精度 RP [mm]",
            exp="E1",
            value=None,
            band=None,
            source="sources.json#ur5-spec",
            why="模擬沒有重複誤差；容許帶上限為原廠規格（依機型代入）",
        ),
        "abs_rms_mm": dict(
            label="DH 模型絕對精度（配準後 RMS）[mm]",
            exp="E1",
            value=0.0,
            band=[0, 1.0],
            source="../../test-reports/2026-11-10_T102.md",
            why="T102 取點 x 向偏差 4 mm 失敗、2 mm 仍成功；運動學誤差留一半裕度",
        ),
        "td_ms": dict(
            label="伺服純延遲 T_d [ms]",
            exp="E2",
            value=0.0,
            band=[0, 53],
            source=t303,
            why="RL（DR 訓練）成功率降到標稱 90 % 的延遲為 53.3 ms；超過則模擬成功率不能直接引用",
        ),
        "wn": dict(
            label="伺服頻寬 ω_n [rad/s]",
            exp="E2",
            value=25.0,
            band=[7.72, None],
            source=t303,
            why="RL（DR 訓練）成功率降到標稱 90 % 的頻寬為 7.72 rad/s；腳本為 4.9 rad/s",
        ),
        "force_gain": dict(
            label="夾持力增益（實際／命令）",
            exp="E3",
            value=1.0,
            band=[0.9, 1.1],
            source="sim",
            why="模擬的夾持力等於命令值；差 10 % 時，T005 建議的 1.5 倍安全係數仍有 1.35 倍",
        ),
        "kappa": dict(
            label="夾持轉折／Coulomb 下限 κ",
            exp="E3",
            value=round(k0, 3),
            band=[0.8, 1.25],
            source="sim",
            why="Coulomb 下限為 1；本項模擬與 T601b1 的兩個引擎都在 1.00–1.20",
        ),
        "place_success": dict(
            label="取放成功率",
            exp="E4",
            value=sim["ur5"]["place_success"][0] / 40,
            band=[0.9, 1.0],
            source="sim",
            why="模擬 40/40；下限 0.9 需至少 35 次全成功才能判定",
        ),
        "place_err_mm": dict(
            label="放置誤差平均 [mm]",
            exp="E4",
            value=round(e0, 3),
            band=[0, round(e0 + 0.5, 3)],
            source="sim",
            why="模擬值加 0.5 mm：教點與座標系配準的合理誤差",
        ),
        "time_beta": dict(
            label="移動時間尺度 β",
            exp="E5",
            value=1.0,
            band=[0.98, 1.02],
            source="sim",
            why="梯形速度模型 T = d/v + v/a；±2 % 仍可看出 10 % 的限速或速度滑桿設錯",
        ),
        "cycle_err_pct": dict(
            label="取放週期預測誤差 [%]",
            exp="E5",
            value=0.0,
            band=[-3, 3],
            source="../../test-reports/2026-11-21_T112.md",
            why="相加式週期模型在模擬的樣本外誤差 ≤ 0.33 %；實機放寬到 3 %",
        ),
        "jaw_half_mm": dict(
            label="閉合方向容許偏移（半寬）[mm]",
            exp="E6",
            value=None,
            band=None,
            source="sim",
            why="幾何值 (開口 − 工件寬)/2；容許 ±1 mm（指尖圓角、量測誤差）",
        ),
        "delay50_ms": dict(
            label="取放腳本的延遲失效邊界 [ms]",
            exp="E6",
            value=162.0,
            band=[132, 192],
            source=t303,
            why="模擬 50 % 失效點 162 ms；±30 ms 仍可與 RL 的 96 ms 區分",
        ),
    }
    out = {
        "protocol": R.PROTOCOL,
        "setup": {**ST.__dict__, "centre": list(ST.centre)},
        "sim": sim,
        "metrics": m,
    }
    T.EXPECTED.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for rb, s in sim.items():
        print(rb, {k: v for k, v in s.items() if k != "grip_scan"})


# ---------------------------------------------------------------------- 蒙地卡羅
MET = (
    "rp_mm",
    "abs_rms_mm",
    "td_ms",
    "wn",
    "force_gain",
    "kappa",
    "place_success",
    "place_err_mm",
    "time_beta",
    "cycle_err_pct",
    "jaw_half_mm",
    "delay50_ms",
)
#: V3 的偏差（真值），依「實務上值得發現」事先選定
DEVIATION = {
    "rp_mm": 0.15,
    "abs_rms_mm": 1.5,
    "td_ms": 80.0,
    "wn": 6.0,
    "force_gain": 0.80,
    "kappa": 1.55,
    "place_success": 0.60,
    "place_err_mm": 1.5,
    "time_beta": 1.05,
    "cycle_err_pct": 5.0,
    "jaw_half_mm": 13.0,
    "delay50_ms": 100.0,
}
_TM = None


def _tmodel():
    global _TM
    if _TM is None:
        _TM = [
            R.parse_detail(p["detail"])["T_model"]
            for p in R.make_plan(ST)
            if p["exp"] == "E5" and p["rep"] == 1
        ]
    return _TM


def _abs_truth(target: float):
    """把 TRUTH_B 的 DH 誤差等比縮放，使母體 RMS＝target（二分）。"""
    import dataclasses

    b = T.TRUTH_B
    f = lambda k: dataclasses.replace(  # noqa: E731
        T.Truth(),
        dh_a=tuple(k * np.array(b.dh_a)),
        dh_d=tuple(k * np.array(b.dh_d)),
        dh_theta=tuple(k * np.array(b.dh_theta)),
    )
    lo, hi = 0.0, 3.0
    for _ in range(10):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if T.true_abs_rms(ST, f(mid)) < target else (lo, mid)
    return f((lo + hi) / 2)


_ABS: dict = {}


def draw(metric: str, truth: float, rng, n: dict) -> dict:
    """一次虛擬實驗中某指標的估計（不寫檔）。truth 為該指標的真值。"""
    if metric == "rp_mm":
        return T.draw_repeat(rng, truth / R.rp_maxwell(1.0), n["E1R_cycles"])
    if metric == "abs_rms_mm":
        if truth not in _ABS:
            _ABS[truth] = _abs_truth(truth)
        return T.draw_abs(rng, ST, _ABS[truth], n["E1A_poses"], n["E1A_visits"])
    if metric == "td_ms":
        return T.draw_servo(rng, 25.0, truth / 1e3, ST.spec.rate, n["E2_reps"])["td_ms"]
    if metric == "wn":
        return T.draw_servo(rng, truth, 0.030, ST.spec.rate, n["E2_reps"])["wn"]
    if metric == "force_gain":
        c = np.repeat(R.E3C_FORCES, n["E3C_reps"])
        return R.force_gain(c, c * truth * (1 + rng.normal(0, 0.03, len(c))))
    if metric == "kappa":
        return T.draw_kappa(rng, ST, truth, n)
    if metric == "place_success":
        return R.success_ci(int(rng.binomial(n["E4"], truth)), n["E4"])
    if metric == "place_err_mm":  # 偏置 b 使 E|b + 雜訊| = truth
        return T.draw_place(rng, n["E4"], (_rice_bias(truth), 0.0))
    if metric == "time_beta":
        return T.draw_time(rng, _tmodel(), truth, 0.03, n["E5_reps"])
    if metric == "cycle_err_pct":
        return R.mean_ci(rng.normal(truth, 1.0, n["E4"]))
    if metric == "jaw_half_mm":
        return T.draw_jaw(rng, ST, truth, n)
    return T.draw_dose(rng, R.E6D_LEVELS, n["E6D_reps"], truth, 10.0, -1)


_RB: dict = {}


def _rice_bias(mean: float, s: float = 0.16) -> float:
    """Rice 分布平均＝mean 時的偏置。"""
    from scipy import stats
    from scipy.optimize import brentq

    if mean not in _RB:
        _RB[mean] = brentq(lambda b: stats.rice.mean(b / s, scale=s) - mean, 0, 5)
    return _RB[mean]


def _mc_job(a):
    metric, truth, n, seed, i0, m, band = a
    c = {"cover": 0, "agree": 0, "differ": 0, "inconclusive": 0, "nonfinite": 0}
    half, est = [], []
    for i in range(i0, i0 + m):
        e = draw(metric, truth, np.random.default_rng([seed, MET.index(metric), i]), n)
        c[R.verdict(e, band)] += 1
        if not np.isfinite(e["value"]):
            c["nonfinite"] += 1
            continue
        c["cover"] += int(e["lo"] <= truth <= e["hi"])
        half.append((e["hi"] - e["lo"]) / 2)
        est.append(e["value"])
    return metric, truth, json.dumps(n, sort_keys=True), m, c, half, est


def run_mc(cases, seed, chunk=125):
    """cases：(metric, truth, n, band, 次數)。回傳每個案例的比例。"""
    jobs = [(m, t, n, seed, i, min(chunk, k - i), b) for m, t, n, b, k in cases for i in range(0, k, chunk)]
    agg: dict = {}
    for m, t, n, k, c, h, e in pmap(_mc_job, jobs):
        a = agg.setdefault((m, t, n), {"reps": 0, "c": dict.fromkeys(c, 0), "h": [], "e": []})
        a["reps"] += k
        a["h"] += h
        a["e"] += e
        for q in c:
            a["c"][q] += c[q]
    out = []
    for m, t, n, _, _ in cases:
        a = agg[(m, t, json.dumps(n, sort_keys=True))]
        out.append(
            {
                "metric": m,
                "truth": t,
                "reps": a["reps"],
                **{k: v / a["reps"] for k, v in a["c"].items()},
                "half_median": float(np.median(a["h"])) if a["h"] else None,
                "bias": float(np.mean(a["e"]) - t) if a["e"] else None,
            }
        )
    return out


def bands() -> dict:
    return R.load_expected(T.EXPECTED, ST)["metrics"]


#: 設計階段比較的樣本數：指標 → (N 的鍵, 選項)
DESIGN = {
    "rp_mm": ("E1R_cycles", (10, 20, 30, 50)),
    "abs_rms_mm": ("E1A_poses", (10, 15, 20, 30)),
    "td_ms": ("E2_reps", (3, 5, 8)),
    "kappa": ("E3F_reps", (3, 5, 8, 12)),
    "place_success": ("E4", (24, 36, 40, 60)),
    "place_err_mm": ("E4", (10, 24, 40)),
    "time_beta": ("E5_moves", (4, 8)),
    "jaw_half_mm": ("E6Y_reps", (2, 3, 5, 8)),
    "delay50_ms": ("E6D_reps", (5, 10, 20, 30)),
}


def centre(metric: str, ex: dict) -> float:
    """「與模擬一致」時的真值：大多為模擬預期；模擬為 0 的量改用規格等級的小值。"""
    return {"rp_mm": 0.6 * ST.spec.rp_mm, "abs_rms_mm": 0.3, "td_ms": 12.0}.get(metric, ex[metric]["value"])


def design():
    ex, cases, tag = bands(), [], []
    for m, (key, opts) in DESIGN.items():
        if m == "time_beta":
            continue
        for o in opts:
            n = {**R.N, key: o}
            cases += [(m, centre(m, ex), n, ex[m]["band"], 200), (m, DEVIATION[m], n, ex[m]["band"], 200)]
            tag += [(m, key, o, "center"), (m, key, o, "deviation")]
    r = [
        {**x, "key": k, "n_opt": o, "at": a}
        for x, (_, k, o, a) in zip(run_mc(cases, 1, 50), tag, strict=True)
    ]
    save("design", r)
    for x in r:
        print(
            f"{x['metric']:14s} {x['key']}={x['n_opt']:<3} {x['at']:9s} 真值 {x['truth']:<6.3g} 一致 {x['agree']:.2f} "
            f"不同 {x['differ']:.2f} 無法判定 {x['inconclusive']:.2f} 涵蓋 {x['cover']:.3f} 半寬 {x['half_median']:.3g}"
        )


def mc():
    ex, cases, at = bands(), [], []
    for m in MET:
        k = 500 if m in ("td_ms", "wn") else 1000
        b = ex[m]["band"]
        pts = [("center", centre(m, ex)), ("deviation", DEVIATION[m])]
        pts += [
            (f"edge_{s}", v)
            for s, v in zip(("lo", "hi"), b, strict=True)
            if v is not None and not (v == 0 or (m == "place_success" and v == 1))
        ]
        for a, t in pts:
            cases.append((m, t, R.N, b, k))
            at.append(a)
    r = [{**x, "at": a} for x, a in zip(run_mc(cases, 2), at, strict=True)]
    save("mc", r)
    for x in r:
        print(
            f"{x['metric']:14s} {x['at']:9s} 真值 {x['truth']:<7.3g} 一致 {x['agree']:.3f} 不同 {x['differ']:.3f} "
            f"無法判定 {x['inconclusive']:.3f} 涵蓋 {x['cover']:.3f} 半寬 {x['half_median']:.3g} 偏差 {x['bias']:+.2g}"
        )


# ---------------------------------------------------------------------- 資料把關
SMALL = {
    "E1R_cycles": 6,
    "E1U": 6,
    "E1A_poses": 6,
    "E1A_visits": 1,
    "E2_reps": 2,
    "E3M": 4,
    "E3C_reps": 1,
    "E3F_reps": 2,
    "E4": 8,
    "E5_moves": 2,
    "E5_reps": 1,
    "E5G": 3,
    "E6Y_reps": 2,
    "E6D_reps": 2,
}


def _edit_trial(d: Path, fn, tid=None, exp=None, k=0):
    rows = list(csv.DictReader((d / "trials.csv").open(encoding="utf-8")))
    idx = [
        i for i, r in enumerate(rows) if r["trial_id"] == tid or (exp and r["trial_id"].startswith(exp + "-"))
    ]
    fn(rows, idx[k])
    with (d / "trials.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, R.TRIAL_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _set(**kw):
    return lambda rows, i: rows[i].update({k: (v(rows[i]) if callable(v) else v) for k, v in kw.items()})


def _edit_log(d: Path, exp: str, fn):
    f = sorted((d / "logs").glob(f"{exp}-*"))[0]
    ln = gzip.decompress(f.read_bytes()).decode().strip().splitlines()
    head, A = ln[0].split(), np.array([[float(x) for x in s.split()] for s in ln[1:]])
    head, A = fn(head, A)
    f.write_bytes(
        gzip.compress(
            ("\n".join([" ".join(head), *(" ".join(f"{x:.9g}" for x in r) for r in A)]) + "\n").encode(), 1
        )
    )


def _scale(pat, k):
    def f(h, A):
        for i, c in enumerate(h):
            if c.startswith(pat) and (pat != "actual_TCP_pose" or int(c[-1]) < 3):
                A[:, i] *= k
        return h, A

    return f


def _col(name, v, row=None):
    def f(h, A):
        A[slice(None) if row is None else row, h.index(name)] = v
        return h, A

    return f


def _drop_col(name):
    return lambda h, A: ([c for c in h if c != name], np.delete(A, h.index(name), 1))


def _swap(h, A):
    A[[50, 51]] = A[[51, 50]]
    return h, A


def _manifest(d: Path, fn):
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    fn(m)
    (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")


def _del_row(rows, i):
    del rows[i]


def _dup_row(rows, i):
    rows.append(dict(rows[i]))


FAULTS = {
    "trials：E3F 命令力沒有依現場 μ 換算": lambda d: _edit_trial(
        d, _set(value=lambda r: f"{float(r['value']) * 1.3}"), exp="E3F"
    ),
    "log：關節角單位為度": lambda d: _edit_log(d, "E1A", _scale("actual_q_", 57.29578)),
    "log：TCP 位置單位為毫米": lambda d: _edit_log(d, "E1A", _scale("actual_TCP_pose", 1000)),
    "log：含 NaN": lambda d: _edit_log(d, "E5", _col("actual_q_2", np.nan, 20)),
    "log：時間戳倒退": lambda d: _edit_log(d, "E5", _swap),
    "log：缺少 actual_qd 欄": lambda d: _edit_log(d, "E5", _drop_col("actual_qd_3")),
    "log：E2 沒有命令角": lambda d: _edit_log(d, "E2", _drop_col(R.CMD_COLS[2])),
    "log：E5 沒有動作標記": lambda d: _edit_log(d, "E5", _drop_col(R.MARK)),
    "log：E5 標記整段為 1": lambda d: _edit_log(d, "E5", _col(R.MARK, 1)),
    "log：掉包 40 %": lambda d: _edit_log(
        d, "E2", lambda h, A: (h, A[np.random.default_rng(0).random(len(A)) > 0.4])
    ),
    "log：取樣率與 manifest 不符": lambda d: _edit_log(d, "E2", lambda h, A: (h, A[::4])),
    "log：期間發生保護停止": lambda d: _edit_log(d, "E5", _col("safety_status", 3, 30)),
    "log：檔案遺失": lambda d: sorted((d / "logs").glob("E5-*"))[0].unlink(),
    "計畫：鎖定後被修改": lambda d: (d / "plan.csv").write_text(
        (d / "plan.csv").read_text(encoding="utf-8").replace("E3F,", "E3F, ", 1), encoding="utf-8"
    ),
    "trials：刪掉一列": lambda d: _edit_trial(d, _del_row, exp="E3F"),
    "trials：重複一列": lambda d: _edit_trial(d, _dup_row, exp="E3F"),
    "trials：計畫外的編號": lambda d: _edit_trial(d, _set(trial_id="E3F-999"), exp="E3F"),
    "trials：剔除沒寫原因": lambda d: _edit_trial(d, _set(exclude="1"), exp="E6Y"),
    "trials：剔除原因為「結果不好」": lambda d: _edit_trial(
        d, _set(exclude="1", reason="bad result"), exp="E6Y"
    ),
    "trials：未執行沒寫原因": lambda d: _edit_trial(d, _set(done=""), exp="E4"),
    "trials：成功欄填 2": lambda d: _edit_trial(d, _set(success="2"), exp="E6D"),
    "trials：量測值空白": lambda d: _edit_trial(d, _set(z_mm=""), exp="E1R"),
    "trials：量測值不是數字": lambda d: _edit_trial(d, _set(value="18,5"), exp="E3M"),
    "trials：E1R 單位為 µm": lambda d: [
        _edit_trial(
            d,
            _set(x_mm=lambda r: f"{float(r['x_mm']) * 1e3}", y_mm=lambda r: f"{float(r['y_mm']) * 1e3}"),
            exp="E1R",
            k=k,
        )
        for k in range(30)
    ],
    "trials：傾斜角為 rad": lambda d: _edit_trial(d, _set(value="0.29"), exp="E3M"),
    "trials：夾持力為 kgf": lambda d: _edit_trial(d, _set(value="2.55"), exp="E3C"),
    "trials：週期為毫秒": lambda d: _edit_trial(d, _set(value="6950"), exp="E4"),
    "trials：成功但誤差 30 mm": lambda d: _edit_trial(d, _set(x_mm="30", success="1"), exp="E4"),
    "manifest：安全確認未完成": lambda d: _manifest(
        d, lambda m: m["safety"].update(emergency_stop_tested=False)
    ),
    "manifest：沒有 synthetic 旗標": lambda d: _manifest(d, lambda m: m.pop("synthetic")),
    "manifest：未填儀器不確定度": lambda d: _manifest(
        d, lambda m: m["instrument"].update(uncertainty_mm=None)
    ),
    "manifest：協定版本不同": lambda d: _manifest(d, lambda m: m.update(protocol="T609-0.9")),
    "manifest：機型填錯（ur5 ↔ ur5e）": lambda d: _manifest(d, lambda m: m["setup"].update(robot="ur5e")),
    "manifest：TCP 偏移差 20 mm": lambda d: _manifest(d, lambda m: m["tcp_offset"].__setitem__(2, 0.115)),
}
BLIND = {
    "成功／失敗填反一次": lambda d: _edit_trial(
        d, _set(success=lambda r: str(1 - int(r["success"]))), exp="E6Y"
    ),
    "E4 的 x、y 對調": lambda d: _edit_trial(
        d, lambda rows, i: rows[i].update(x_mm=rows[i]["y_mm"], y_mm=rows[i]["x_mm"]), exp="E4"
    ),
    "工件質量填錯（2.0 → 1.5 kg）": lambda d: _manifest(d, lambda m: m["setup"].update(grip_mass=1.5)),
    "TCP 偏移差 5 mm": lambda d: _manifest(d, lambda m: m["tcp_offset"].__setitem__(2, 0.100)),
}


def _gate_job(a):
    kind, name, seed = a
    d = CACHE / "gate" / f"{kind}_{seed}_{abs(hash(name)) % 10**8}"
    shutil.rmtree(d, ignore_errors=True)
    rb = ("ur5", "ur5e")[seed % 2] if kind == "clean" else "ur5"
    tr = (T.TRUTH_A, T.TRUTH_B)[(seed // 2) % 2]
    T.quick_session(d, R.Setup(robot=rb), tr, seed, SMALL, rate=125.0)
    if kind != "clean":
        ok0 = R.load_session(d).ok
        (FAULTS if kind == "fault" else BLIND)[name](d)
    s = R.load_session(d)
    shutil.rmtree(d, ignore_errors=True)
    return {
        "kind": kind,
        "name": name,
        "seed": seed,
        "errors": s.errors[:2],
        "rejected": not s.ok,
        "clean_before": kind == "clean" or ok0,
    }


def gate():
    jobs = (
        [("fault", k, 0) for k in FAULTS]
        + [("blind", k, 0) for k in BLIND]
        + [("clean", "", i) for i in range(100)]
    )
    r = pmap(_gate_job, jobs)
    save("gate", r)
    for x in r:
        if x["kind"] != "clean" or x["rejected"]:
            print(x["kind"], "拒絕" if x["rejected"] else "未發現", x["name"], "→", x["errors"][:1])
    c = [x for x in r if x["kind"] == "clean"]
    print(f"乾淨 session 被拒絕 {sum(x['rejected'] for x in c)}/{len(c)}")


# ---------------------------------------------------------------------- 物理演練
def rehearse():
    for name, tr in (("A", T.TRUTH_A), ("B", T.TRUTH_B)):
        t = time.time()
        d = CACHE / f"rehearsal_{name}"
        shutil.rmtree(d, ignore_errors=True)
        T.rehearse(d, ST, tr, seed=609 + (name == "B"))
        s = R.load_session(d)
        print(name, "errors", s.errors[:3], "warnings", s.warnings, f"{time.time() - t:.0f} s")
        ex = R.load_expected(T.EXPECTED, ST)
        an = R.analyse(s, ex)
        save(f"rehearsal_{name}", an)
        print(R.report_md(an, ex))


def truths(tr: T.Truth) -> dict:
    """物理演練各指標的真值（只列有明確定義者）。κ 的真值＝模擬 κ ÷ 夾持面摩擦比。"""
    sim = json.loads(T.EXPECTED.read_text(encoding="utf-8"))["sim"]["ur5"]
    return {
        "rp_mm": R.rp_maxwell(np.hypot(tr.sigma_rep, tr.sigma_inst)),
        "abs_rms_mm": T.true_abs_rms(ST, tr),
        "td_ms": tr.td * 1e3,
        "wn": tr.wn,
        "force_gain": tr.gain,
        "kappa": sim["kappa"] / tr.mu_ratio,
        "time_beta": 1 / tr.speed_scale,
        "jaw_half_mm": (tr.opening_mm - ST.width_mm) / 2,
        "cycle_err_pct": 0.0,
    }


# ---------------------------------------------------------------------- 彙總
def save(name, obj):
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, default=float), encoding="utf-8")


def load(name):
    return json.loads((CACHE / f"{name}.json").read_text(encoding="utf-8"))


def analyse():
    import numpy

    M, ex = load("mc"), bands()
    at = lambda a: [x for x in M if x["at"].startswith(a)]  # noqa: E731
    v1 = {x["metric"]: x["cover"] for x in at("center")}
    edge = [max(x["agree"], x["differ"]) for x in at("edge")]
    g = load("gate")
    A, B = load("rehearsal_A"), load("rehearsal_B")
    reh = {}
    for nm, an, tr in (("A", A, T.TRUTH_A), ("B", B, T.TRUTH_B)):
        tv = truths(tr)
        reh[nm] = {
            "truth": tv,
            "in_ci": {k: bool(an["metrics"][k]["lo"] <= v <= an["metrics"][k]["hi"]) for k, v in tv.items()},
            "verdict": {k: an["metrics"][k]["verdict"] for k in MET},
        }
    want_b = {k: "differ" for k in MET} | {
        "place_success": "agree",
        "cycle_err_pct": "agree",
        "delay50_ms": "missing",
    }
    J = {
        "V1": {"min_cover": min(v1.values()), "metric": min(v1, key=v1.get), "ok": min(v1.values()) >= 0.92},
        "V2": {"max_wrong": max(edge), "ok": max(edge) <= 0.05},
        "V3": {
            "min_agree": min(x["agree"] for x in at("center")),
            "min_differ": min(x["differ"] for x in at("dev")),
        },
        "V4": {
            "detected": sum(x["rejected"] for x in g if x["kind"] == "fault"),
            "faults": sum(x["kind"] == "fault" for x in g),
            "clean_before": all(x["clean_before"] for x in g),
            "false_reject": sum(x["rejected"] for x in g if x["kind"] == "clean"),
            "clean": sum(x["kind"] == "clean" for x in g),
        },
        "V5": {
            "A_ok": all(v == "agree" for v in reh["A"]["verdict"].values()),
            "B_wrong": [k for k in MET if reh["B"]["verdict"][k] != want_b[k]],
            "in_ci": [
                sum(sum(r["in_ci"].values()) for r in reh.values()),
                sum(len(r["in_ci"]) for r in reh.values()),
            ],
        },
    }
    J["V3"]["ok"] = J["V3"]["min_agree"] >= 0.8 and J["V3"]["min_differ"] >= 0.8
    J["V4"]["ok"] = (
        J["V4"]["detected"] == J["V4"]["faults"] and J["V4"]["false_reject"] == 0 and J["V4"]["clean_before"]
    )
    k, n = J["V5"]["in_ci"]
    J["V5"]["ok"] = J["V5"]["A_ok"] and not J["V5"]["B_wrong"] and k / n >= 0.8
    for an in (A, B):
        for f in an["extra"].get("servo", {}).get("fits", []):
            f.pop("w", None)
    out = {
        "tag": TAG,
        "numpy": numpy.__version__,
        "setup": {**ST.__dict__, "centre": list(ST.centre)},
        "N": R.N,
        "n_trials": len(R.make_plan(ST)),
        "criteria": J,
        "mc": M,
        "design": load("design"),
        "gate": g,
        "rehearsal": {"A": A, "B": B, **{f"{k}_check": v for k, v in reh.items()}},
        "expected": json.loads(T.EXPECTED.read_text(encoding="utf-8")),
        "bands": ex,
    }
    DATA.joinpath(f"{TAG}.json").write_text(
        json.dumps(out, ensure_ascii=False, separators=(",", ":"), default=float), encoding="utf-8"
    )
    print(json.dumps(J, ensure_ascii=False, indent=1))
    print(json.dumps(reh, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in ("expected", "design", "mc", "gate", "rehearse", "analyse"):
        ap.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    for f in ("expected", "design", "mc", "gate", "rehearse", "analyse"):
        if getattr(a, f):
            globals()[f]()
