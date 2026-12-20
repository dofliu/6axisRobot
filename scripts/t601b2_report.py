"""T601b2 報告資料：T109 倒角滑入力比、T108 力控觸地超越量的 自寫接觸模型／PyBullet vs MuJoCo vs 解析模型 → JSON＋圖。

量測（皆為實際執行；`sixaxis/mjforce.py`）：
  A 倒角滑入台（T109 §4.1）：penalty（T109 原罰函數模型）與 MuJoCo 8 種接觸設定，e 掃描（μ 0.3）與 μ 掃描（e 0.8 mm）；
    MuJoCo 滑動段逐點接觸（點數、方位角範圍、摩擦飽和度 η、穿透）；步長 25 µs 檢查；PyBullet 原生接觸探測 2 組
  B 力控觸地（T108 §5.2）：6 個 k_e × 2 種阻尼 × 6 種接觸（pb_w/mj_w/mj_wd/mj_m01/mj_m90/mj_def）× 感測雜訊 {0.3, 0} N；
    一維模型：彈簧（T108）、彈簧＋1 ms 感測延遲、MuJoCo 軟約束＋1 ms 感測延遲（K、B、Â 由模擬讀出，無擬合）
用法：PYTHONPATH=. python3 scripts/t601b2_report.py [YYYY-MM-DD] [--procs 4]   （約 4.5 分鐘／4 行程）
      --summary：不重跑，由既有 JSON 的逐筆 rows 重算彙總與圖
"""

from __future__ import annotations

import json
import multiprocessing as mp
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from sixaxis import mjforce as MF  # noqa: E402
from sixaxis.finishing import (  # noqa: E402
    FinishParams,
    ForceParams,
    PadModel,
    Surface,
    line_on,
    loop_model,
    routh_kcrit,
)
from sixaxis.insertion import capture_radius, chamfer_ratio  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
TASK = "T601b2"
args = [a for a in sys.argv[1:] if not a.startswith("--")]
DATE = args[0] if args else time.strftime("%Y-%m-%d")
PROCS = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 4
TAG = f"{DATE}_{TASK}"

E_LIST = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # mm（T109 §4.1）
MU_LIST = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
MJV = list(MF.CONTACT)  # pyr, pyr_ns, ell, ell10, ell_ns, ell_tc4, pyr_tc1, ell_tc1
KE_LIST = [1e4, 5e4, 2e5, 5e5, 1e6, 2e6]  # T108 §5.2
TD = list(MF.TD_CONTACT)
C_SURF = (0.45, 0.0, 0.15)
T109_JSON = DATA / "2026-11-18_T109_metrics.json"
T108_JSON = DATA / "2026-11-16_T108_metrics.json"
FP0 = ForceParams()


def job(t: dict) -> dict:
    k = t["kind"]
    t0 = time.perf_counter()
    if k == "cham":
        e, mu = t["e_mm"] * 1e-3, t["mu"]
        if t["engine"] == "penalty":
            r = MF.chamfer_penalty(e, mu, series=t.get("series", False))
        else:
            r = MF.chamfer_mj(e, mu, t["engine"], series=t.get("series", False))
    elif k == "cham_dt":
        s = MF.MJChamferBench(t["e_mm"] * 1e-3, t["mu"], t["engine"], dt=t["dt"])
        vv = np.array([0, 0, -MF.CH_V])
        nsub = int(round(1e-3 / s.dt))
        fl, fa, dd = [], [], []
        for _ in range(3000):
            acc = sum(s.step(vv) for _ in range(nsub))
            F = -acc / nsub
            fl.append(-F[0])
            fa.append(F[2] + MF.PEG.mass * 9.81)
            dd.append(s.depth())
            if dd[-1] > 0.003:
                break
        r = {"engine": "mj", "contact": t["engine"], "dt": t["dt"],
             **MF.chamfer_metrics(fl, fa, dd, t["e_mm"] * 1e-3, t["mu"])}
    elif k == "pb_probe":
        r = MF.chamfer_pb_probe(peg_shape=t["peg"], margin=t["margin"])
    elif k == "touch":
        ke, D = t["k_e"], t["D"]
        c = MF.make_finish_cell(t["contact"], pad=PadModel(k_e=ke))
        try:
            s = Surface(C_SURF, size=(0.16, 0.10))
            c.add_surface(s)
            fp = ForceParams(D=D, sigma_F=t["sigma"])
            res = MF.touchdown_seq(c, line_on(s, -0.02, 0.02, 0.0), FinishParams(force=fp))
            F = res.pop("F")
            q0n = res.pop("q0n")
            r = {**res, "F_ser": F[:1500:2].tolist()}
            if t["contact"] != "pb_w":
                r["lam"] = c.normal_mass(q0n, s.n)
                if c.native:
                    # 軟約束參數：觸地後的接觸列（K、B、Â 為常數；阻抗與 R 隨穿透）
                    r["soft"] = c.soft_params()
                    r["soft"].update(c.soft)
                    r["pen_end_mm"] = float(c.frec["dmax"][-1] * 1e3)
            else:
                from sixaxis.finishing import normal_mass

                r["lam"] = normal_mass(c, q0n, s.n)
        finally:
            c.close()
    else:
        raise ValueError(k)
    if "series" in r:
        r["series"] = {key: list(v[::2]) for key, v in r["series"].items()}
    if "F_ser" in r and not (t.get("sigma") == FP0.sigma_F and t.get("D_mode") == "fixed"):
        r.pop("F_ser")
    r.update({key: v for key, v in t.items() if key not in r})
    if "e_mm" in t:  # 任務值（e·1e3 有浮點尾數）
        r["e_mm"], r["mu"] = t["e_mm"], t["mu"]
    r["wall_s"] = time.perf_counter() - t0
    return r


def run_jobs(tasks: list[dict]) -> list[dict]:
    with mp.get_context("spawn").Pool(PROCS) as pool:
        return pool.map(job, sorted(tasks, key=lambda t: -t.get("cost", 1)), chunksize=1)


def tasks_all() -> list[dict]:
    T = []
    engines = ["penalty"] + MJV
    for eng in engines:
        cost = 3 if eng == "penalty" else 2
        for e in E_LIST:
            T.append({"kind": "cham", "set": "cham_e", "engine": eng, "e_mm": e, "mu": 0.3, "cost": cost,
                      "series": e == 0.8})
        for mu in MU_LIST:
            if mu == 0.3:
                continue
            T.append({"kind": "cham", "set": "cham_mu", "engine": eng, "e_mm": 0.8, "mu": mu, "cost": cost})
    T += [{"kind": "cham_dt", "set": "cham_dt", "engine": c, "e_mm": 0.8, "mu": 0.3, "dt": dt, "cost": 4}
          for c in ("pyr", "ell") for dt in (2.5e-5,)]
    T += [{"kind": "pb_probe", "set": "pb_probe", "peg": p, "margin": mg, "cost": 9}
          for p, mg in (("cylinder", None), ("hull", 0.0))]
    for ke in KE_LIST:
        for dmode in ("fixed", "crit"):
            D = FP0.D if dmode == "fixed" else float(2 * np.sqrt(ke * FP0.M))
            for c in TD:
                for sg in (FP0.sigma_F, 0.0):
                    T.append({"kind": "touch", "set": "touch", "contact": c, "k_e": ke, "D": D, "D_mode": dmode,
                              "sigma": sg, "cost": 1})
    return T


def sel(M, **kw):
    return [r for r in M["rows"] if all(r.get(k) == v for k, v in kw.items())]


def main():
    if "--summary" in sys.argv:
        M = json.loads((DATA / f"{TAG}.json").read_text(encoding="utf-8"))
    else:
        t_start = time.perf_counter()
        M = {"date": DATE, "task": TASK,
             "versions": {"python": platform.python_version(), "numpy": np.__version__,
                          "mujoco": mujoco.__version__, "pybullet": version("pybullet")},
             "params": {"peg": MF.PEG.__dict__, "hole": {**MF.HOLE.__dict__, "block": list(MF.HOLE.block)},
                        "rcc": MF.RCC.__dict__, "n_sec": MF.N_SEC, "ch_dt": MF.CH_DT, "ch_v": MF.CH_V,
                        "contact_variants": MF.CONTACT, "tc0": MF.TC0, "e_cap_mm": capture_radius(MF.PEG, MF.HOLE) * 1e3,
                        "E_LIST": E_LIST, "MU_LIST": MU_LIST, "KE_LIST": KE_LIST, "touch_contacts": TD,
                        "force": FP0.__dict__, "solimp_def": MF.SOLIMP_DEF}}
        tasks = tasks_all()
        print(f"{len(tasks)} jobs …", flush=True)
        M["rows"] = run_jobs(tasks)
        M["wall_s"] = time.perf_counter() - t_start
        (DATA / f"{TAG}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False), encoding="utf-8")
    summarize(M)
    (DATA / f"{TAG}.json").write_text(json.dumps(M, indent=1, ensure_ascii=False), encoding="utf-8")
    figures(M)
    print(json.dumps(M["summary"], indent=1, ensure_ascii=False)[:5000])
    if "wall_s" in M:
        print(f"wall {M['wall_s']:.1f} s")


def summarize(M):
    S = {}
    # ---------------- A 倒角台
    t109 = json.loads(T109_JSON.read_text(encoding="utf-8"))
    ref = {round(c["e_mm"], 3): c for c in t109["chamfer"]}
    pen = sorted(sel(M, set="cham_e", contact="penalty"), key=lambda r: r["e_mm"])
    S["t109_repro"] = {
        "max_abs_diff": max(max(abs(r[k] - ref[round(r["e_mm"], 3)][k]) for k in ("F_lat_peak", "F_ax_peak"))
                            for r in pen),
        "ratio_max_abs_diff": max(abs(r["ratio_med"] - ref[round(r["e_mm"], 3)]["ratio_med"]) for r in pen
                                  if np.isfinite(r["ratio_med"])),
        "n": len(pen)}
    cham = {}
    for eng in ["penalty"] + MJV:
        re = sorted(sel(M, set="cham_e", contact=eng), key=lambda r: r["e_mm"])
        rm = sorted(sel(M, set="cham_mu", contact=eng) + [r for r in re if r["e_mm"] == 0.8], key=lambda r: r["mu"])
        ok = [r for r in re if r["e_mm"] >= 0.4]  # e − c ≥ 0.32 mm：T109 起有滑動段
        cham[eng] = {
            "ratio_e08_mu03": next(r["ratio_med"] for r in re if r["e_mm"] == 0.8),
            "ratio_err_pct_e08": (next(r["ratio_med"] for r in re if r["e_mm"] == 0.8) / chamfer_ratio(0.3) - 1) * 100,
            "ratio_err_pct_mu": {f"{r['mu']:.1f}": (r["ratio_med"] / r["ratio_pred"] - 1) * 100 for r in rm},
            "ratio_err_pct_e": {f"{r['e_mm']:.1f}": (r["ratio_med"] / r["ratio_pred"] - 1) * 100 for r in ok
                                if np.isfinite(r["ratio_med"])},
            "max_abs_ratio_err_pct": max(abs(r["ratio_med"] / r["ratio_pred"] - 1) * 100 for r in rm + ok
                                         if np.isfinite(r["ratio_med"])),
            "lat_err_pct": {f"{r['e_mm']:.1f}": (r["F_lat_peak"] / r["pred"]["F_lat"] - 1) * 100 for r in re},
            "lat_err_pct_max_e04": max(abs(r["F_lat_peak"] / r["pred"]["F_lat"] - 1) * 100 for r in re if r["e_mm"] >= 0.4),
            "slide": {key: next((r.get(f"slide_{key}") for r in re if r["e_mm"] == 0.8), None)
                      for key in ("n", "phi_span_deg", "phi_rms_deg", "eta", "pen_mm", "ratio_contact")},
        }
    S["cham"] = cham
    S["cham_dt"] = [{"contact": r["contact"], "dt": r["dt"], "ratio_med": r["ratio_med"],
                     "ratio_dt50": cham[r["contact"]]["ratio_e08_mu03"], "F_lat_peak": r["F_lat_peak"]}
                    for r in sel(M, set="cham_dt")]
    S["pb_probe"] = sel(M, set="pb_probe")
    # ---------------- B 觸地
    t108 = json.loads(T108_JSON.read_text(encoding="utf-8"))
    ref8 = {(r["k_e"], r["D_mode"]): r for r in t108["touchdown"]}
    lamv = [r["lam"] for r in sel(M, set="touch")]
    lam = float(np.mean([r["lam"] for r in sel(M, set="touch", contact="mj_w")]))
    S["lam"] = {"mj": lam, "pb": float(np.mean([r["lam"] for r in sel(M, set="touch", contact="pb_w")])),
                "spread": float(np.ptp(lamv)), "t108_raster": t108["lambda_n"]}
    rows = []
    for ke in KE_LIST:
        for dmode in ("fixed", "crit"):
            D = FP0.D if dmode == "fixed" else float(2 * np.sqrt(ke * FP0.M))
            row = {"k_e": ke, "D": D, "D_mode": dmode, "zeta_ideal": loop_model(ke, FP0.M, D)["zeta"],
                   "routh_kcrit": routh_kcrit(FP0.M, D, FP0.f_c), "t108_sim_os": ref8[(ke, dmode)]["sim_os"],
                   "t108_pred_servo_os": ref8[(ke, dmode)]["pred_servo_os"]}
            kw = dict(lam=lam, M=FP0.M, D=D, F_d=FP0.F_d, v_app=FP0.v_app, f_c=FP0.f_c)
            p0 = MF.predict_touchdown_1d("spring", k_e=ke, **kw)
            p1 = MF.predict_touchdown_1d("spring", k_e=ke, delay=1e-3, **kw)
            row.update(pred_spring=p0["overshoot"], pred_spring_osc=p0["osc_std"], pred_spring_d1=p1["overshoot"],
                       pred_spring_d1_osc=p1["osc_std"])
            for c in TD:
                for sg, lab in ((FP0.sigma_F, ""), (0.0, "_n0")):
                    r = sel(M, set="touch", contact=c, k_e=ke, D_mode=dmode, sigma=sg)[0]
                    row[f"{c}{lab}_os"] = r["sim_os"]
                    row[f"{c}{lab}_land"] = r["land_s"]
                    row[f"{c}{lab}_ok"] = r["landed"]
                    row[f"{c}{lab}_tail"] = r["tail_std"]
                if c in ("mj_m01", "mj_m90", "mj_def"):
                    sp = dict(sel(M, set="touch", contact=c, k_e=ke, D_mode=dmode, sigma=0.0)[0]["soft"])
                    if "solimp" not in sp:  # 回合結束時剛好離地（發散）：用同一設定的常數（K、B、Â 不隨狀態）
                        sp.update(K=sp["K_target"], B=0.0, imp=sp["d0"], solimp=[sp["d0"], sp["d0"], 0.001, 0.5, 2.0])
                    si = tuple(sp["solimp"])
                    ps = MF.predict_touchdown_1d("soft", K=sp["K"], B=sp["B"], A_hat=sp["A_hat"], solimp=si,
                                                 delay=1e-3, **kw)
                    row[f"{c}_pred_soft"] = ps["overshoot"]
                    row[f"{c}_pred_soft_osc"] = ps["osc_std"]
                    d_st = MF.impedance(FP0.F_d / ke if c != "mj_def" else 2e-4, si)
                    row[f"{c}_kstat"] = MF.static_stiffness(sp["K"], sp["A_hat"], sp["imp"])
                    row[f"{c}_imp"] = sp["imp"]
                    row[f"{c}_K"] = sp["K"]
                    row[f"{c}_B"] = sp["B"]
                    row[f"{c}_d_static_guess"] = d_st
            rows.append(row)
    S["touch"] = rows

    def mx(key_a, key_b, filt=lambda r: True):
        v = [abs(r[key_a] - r[key_b]) * 100 for r in rows if filt(r)]
        return max(v) if v else None

    stable = lambda r: r["pb_w_ok"] and r["mj_w_ok"]  # noqa: E731
    S["touch_cmp"] = {
        "pbw_vs_t108_max_pp": mx("pb_w_os", "t108_sim_os"),
        "mjw_vs_pbw_max_pp": mx("mj_w_os", "pb_w_os", stable),
        "mjw_vs_pbw_max_pp_all": mx("mj_w_os", "pb_w_os"),
        "mjw_n0_vs_spring_max_pp": mx("mj_w_n0_os", "pred_spring", stable),
        "mjwd_n0_vs_spring_d1_max_pp": mx("mj_wd_n0_os", "pred_spring_d1", lambda r: r["mj_wd_ok"]),
        "mjwd_vs_mjw_max_pp": mx("mj_wd_os", "mj_w_os", lambda r: r["mj_wd_ok"] and r["mj_w_ok"]),
        "soft_n0_vs_pred_max_pp": {c: mx(f"{c}_n0_os", f"{c}_pred_soft", lambda r, c=c: r[f"{c}_n0_ok"])
                                   for c in ("mj_m01", "mj_m90", "mj_def")},
        "soft_n0_vs_pred_max_pp_le2e5": {c: mx(f"{c}_n0_os", f"{c}_pred_soft", lambda r, c=c: r["k_e"] <= 2e5)
                                         for c in ("mj_m01", "mj_m90", "mj_def")},
        "spring_vs_m90_n0_max_pp_le2e5": mx("mj_m90_n0_os", "pred_spring", lambda r: r["k_e"] <= 2e5),
        "mjwd_minus_mjw_pp": {f"{r['k_e']:.0e}_{r['D_mode']}": (r["mj_wd_os"] - r["mj_w_os"]) * 100 for r in rows},
        "m01_vs_mjwd_max_pp": mx("mj_m01_os", "mj_wd_os", lambda r: r["mj_m01_ok"] and r["mj_wd_ok"]),
        "landed": {c: sum(r[f"{c}_ok"] for r in rows) for c in TD},
        "def_os_range": [min(r["mj_def_os"] for r in rows), max(r["mj_def_os"] for r in rows)],
        "def_kstat": rows[0]["mj_def_kstat"],
    }
    M["summary"] = S


ENG_LAB = {"penalty": "penalty (T109)", "pyr": "MJ pyr", "pyr_ns": "MJ pyr_ns", "ell": "MJ ell", "ell10": "MJ ell10",
           "ell_ns": "MJ ell_ns", "ell_tc4": "MJ ell_tc4", "pyr_tc1": "MJ pyr_tc1", "ell_tc1": "MJ ell_tc1"}
TD_LAB = {"pb_w": "PB + Winkler (T108)", "mj_w": "MJ + Winkler", "mj_wd": "MJ + Winkler, sensor 1 ms late",
          "mj_m01": "MJ native d=0.01", "mj_m90": "MJ native d=0.9", "mj_def": "MJ native default"}


def figures(M):
    S = M["summary"]
    # 1 力比 vs μ、e
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    mus = np.linspace(0, 0.5, 51)
    ax[0].plot(mus, [chamfer_ratio(m) for m in mus], "k-", lw=1.5, label="Coulomb (1+μ)/(1−μ)")
    mk = dict(zip(["penalty"] + MJV, "osv^<>dDP"))
    for eng in ["penalty"] + MJV:
        rm = sorted(sel(M, set="cham_mu", contact=eng) + sel(M, set="cham_e", contact=eng, e_mm=0.8), key=lambda r: r["mu"])
        ax[0].plot([r["mu"] for r in rm], [r["ratio_med"] for r in rm], mk[eng], ms=5, ls="none", label=ENG_LAB[eng])
        re = sorted(sel(M, set="cham_e", contact=eng), key=lambda r: r["e_mm"])
        ax[1].plot([r["e_mm"] for r in re], [(r["ratio_med"] / r["ratio_pred"] - 1) * 100 for r in re], mk[eng] + "-",
                   ms=4, lw=0.8, label=ENG_LAB[eng])
    ax[0].set(xlabel="μ", ylabel="F_ax / F_lat (sliding median)", title="Chamfer force ratio (e = 0.8 mm)")
    ax[0].legend(fontsize=7)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xlabel="lateral error e [mm]", ylabel="ratio error vs Coulomb [%]", title="Ratio error vs e (μ = 0.3)")
    cs = S["cham"]
    names = MJV
    ax[2].bar(np.arange(len(names)) - 0.2, [cs[n]["slide"]["phi_rms_deg"] for n in names], 0.4, label="arc φ_rms [deg]")
    ax[2].bar(np.arange(len(names)) + 0.2, [100 * (1 - cs[n]["slide"]["eta"]) for n in names], 0.4,
              label="friction deficit 100(1−η) [%]")
    ax[2].set_xticks(range(len(names)), names, rotation=30, fontsize=8)
    ax[2].set(title="MuJoCo sliding contact (e = 0.8, μ = 0.3)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_chamfer.png", dpi=130)
    plt.close(fig)
    # 2 倒角序列
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for eng in ("penalty", "pyr", "ell", "ell_tc1"):
        r = sel(M, set="cham_e", contact=eng, e_mm=0.8)[0]
        s = r["series"]
        d = np.array(s["depth"]) * 1e3
        ax[0].plot(d, s["F_lat"], label=f"{ENG_LAB[eng]} F_lat", lw=1)
        ax[0].plot(d, s["F_ax"], "--", label=f"{ENG_LAB[eng]} F_ax", lw=1)
        fl, fa = np.array(s["F_lat"]), np.array(s["F_ax"])
        m = fl > 0.3
        ax[1].plot(d[m], fa[m] / fl[m], label=ENG_LAB[eng], lw=1)
    ax[1].axhline(chamfer_ratio(0.3), color="k", lw=1, label="Coulomb")
    for a in ax:
        a.axvspan(0.2, 0.8, color="0.9")
        a.set_xlabel("peg tip depth [mm]")
    ax[0].set(ylabel="force [N]", title="Chamfer crossing, e = 0.8 mm, μ = 0.3", xlim=(-0.1, 1.6), ylim=(-0.5, 12))
    ax[1].set(ylabel="F_ax / F_lat", ylim=(1.4, 2.4), xlim=(0, 1.2), title="Force ratio (grey = sliding band)")
    ax[0].legend(fontsize=6, ncol=2)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_chamfer_series.png", dpi=130)
    plt.close(fig)
    # 3 觸地超越量 vs k_e
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    rows = S["touch"]
    for j, dmode in enumerate(("fixed", "crit")):
        rr = [r for r in rows if r["D_mode"] == dmode]
        ke = [r["k_e"] for r in rr]
        ax[j].plot(ke, [100 * r["pred_spring"] for r in rr], "k-", lw=1.2, label="1-D spring model (T108)")
        for c, m in zip(TD, "osv^Dx"):
            ax[j].plot(ke, [100 * r[f"{c}_os"] for r in rr], m + "--", ms=6, lw=0.8, label=TD_LAB[c], mfc="none")
        for c, ls in (("mj_m90", ":"), ("mj_def", "-.")):
            ax[j].plot(ke, [100 * r[f"{c}_pred_soft"] for r in rr], ls, lw=1.2, label=f"1-D soft model ({c})")
        ax[j].set(xscale="log", yscale="symlog", xlabel="contact stiffness k_e [N/m]", ylabel="touchdown overshoot [%]",
                  title=f"D = {'600 N·s/m' if dmode == 'fixed' else 'critical (ζ = 1)'}")
        ax[j].grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_touchdown.png", dpi=130)
    plt.close(fig)
    # 4 觸地力曲線
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for j, ke in enumerate((5e4, 2e5, 1e6)):
        for c in TD:
            r = sel(M, set="touch", contact=c, k_e=ke, D_mode="fixed", sigma=FP0.sigma_F)[0]
            F = np.array(r["F_ser"])
            ax[j].plot(np.arange(len(F)) * 2e-3, F, lw=1, label=TD_LAB[c])
        ax[j].axhline(FP0.F_d, color="k", lw=0.6)
        ax[j].set(xlim=(0, 0.6), ylim=(0, 60), xlabel="time since first contact [s]", ylabel="normal force [N]",
                  title=f"k_e = {ke:.0e} N/m, D = 600")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_touch_series.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
