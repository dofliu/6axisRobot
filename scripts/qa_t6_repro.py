"""QA 抽查重現（2026-12-08）：T305a 班次工作站與 F002 預觸防護下降。

T305a（`sixaxis.shift.run_shift`，與 `scripts/t305a_report.job` 同一路徑）：
* 逐班重現：飽和 seed 1（開發中三項修正都在這班發現）＋均衡 seed 2，與 data/2026-12-08_T305a.json 比對
  完工時刻序列 fin_times、分類數、入料/積壓、碼垛誤差、Little 積分（逐位元）。
* 加壓探測（報告未涵蓋）：T_a = 10 s（紅色到達率 2.4 件/min，機台上限的 1.9 倍）× seed 7，
  檢查入口逐件入料修正在更重積壓下仍成立（0 警報／0 人員呼叫／0 運動錯誤、成品數 ≈ 機台上限 × 時窗）。

F002（`scripts/f002_report.job`，與報告同一路徑與量測 hook）：
* 逐回合重現：T208d 推移 seed 23（保留）f002=True、T304 P7 nth 1 seed 25 f002=True，與 data/2026-12-08_F002.json 比對。
* 新保留種子：T208d 推移 seed 45–66 × f002 {False, True}（報告用 1–44），檢查保留種子結論（成功 22/22、靜默 0）。

PYTHONPATH=.:scripts python3 scripts/qa_t6_repro.py [procs]
結果逐筆快取於 $QA_RAW（預設 /tmp/qa_t6_raw.jsonl），彙總寫 docs/qa/data/2026-12-08_T6_repro.json。
numpy：兩份報告皆以 2.5.3 產生，重現請用同版本（CLAUDE.md）。
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
REF_SHIFT = ROOT / "data" / "2026-12-08_T305a.json"
REF_F002 = ROOT / "data" / "2026-12-08_F002.json"
OUT = ROOT / "docs" / "qa" / "data" / "2026-12-08_T6_repro.json"
RAW = Path(os.environ.get("QA_RAW", "/tmp/qa_t6_raw.jsonl"))

SHIFT_REPRO = [("saturated", 1, 15.0), ("balanced", 2, 24.0)]
SHIFT_STRESS = [("stress10", 7, 10.0)]
F002_VERIFY = [("t208d", "move", 23, None, True), ("t304", "P7", 25, 1, True)]
F002_NEW = list(range(45, 67))
SHIFT_KEYS = ("finished", "sorted", "n_arrived", "n_sched", "backlog_end", "n_blocked", "wip_end", "t_end",
              "pallet_err_xy_max", "pallet_tilt_max", "t_interlock", "n_cycles", "torque_util", "pretouch_stops")


def _key(j) -> str:
    return json.dumps(j)


def job(j):
    kind = j[0]
    w = time.time()
    if kind == "shift":
        _, cond, seed, T_a = j
        from sixaxis.shift import ShiftConfig, run_shift

        m = run_shift(ShiftConfig(seed=seed, T_shift=1800.0, T_a=T_a, release_fix=False, jam_detect=False,
                                  ban_fix=False, seg_fix=False, contact_fix=False, deadlock_fix=False))
        keep = {k: m[k] for k in SHIFT_KEYS}
        keep.update(fin_times=m["fin_times"], sorted_by=m["sorted_by"], little=m["little"],
                    alarms=[a["kind"] for a in m["alarms"]], operator=[o["why"] for o in m["operator"]],
                    errors=len(m["errors"]), skill_fail=m["skill_fail"], skill_mean_ok=m["skill_mean_ok"],
                    skill_n=m["skill_n"], T_a=T_a, T_m=m["T_m"], mix=m["mix"], fin_interval=m["fin_interval"],
                    series_backlog_max=max((x["backlog"] for x in m["series"]), default=0))
        out = {"job": list(j), "res": keep}
    else:
        import f002_report as F

        out = {"job": list(j), "res": F.job(tuple(j[1:]))}
    out["wall"] = time.time() - w
    out["numpy"] = np.__version__
    return out


def jobs() -> list:
    js = [("shift", c, s, ta) for c, s, ta in SHIFT_REPRO + SHIFT_STRESS]
    js += [("f002",) + v for v in F002_VERIFY]
    js += [("f002", "t208d", "move", s, None, f) for s in F002_NEW for f in (False, True)]
    return [list(j) for j in js]


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=float) == json.dumps(b, sort_keys=True, default=float)


def summarize(done: dict) -> dict:
    ref = json.loads(REF_SHIFT.read_text())
    refruns = {(r["cond"], r["seed"]): r for r in ref["runs"]}
    out = {"numpy": np.__version__, "shift": [], "stress": [], "f002_verify": [], "f002_new": {}}
    for c, s, ta in SHIFT_REPRO:
        r = done.get(_key(["shift", c, s, ta]))
        if not r:
            continue
        g, rr = r["res"], refruns[(c, s)]
        cmp = {k: {"repro": g[k], "report": rr[k], "same": _same(g[k], rr[k])} for k in SHIFT_KEYS}
        cmp["fin_times"] = {"same": _same(g["fin_times"], rr["fin_times"]), "n": len(g["fin_times"]),
                            "max_abs_diff": float(np.max(np.abs(np.subtract(g["fin_times"], rr["fin_times"]))))
                            if len(g["fin_times"]) == len(rr["fin_times"]) and g["fin_times"] else None}
        cmp["little_L"] = {"repro": g["little"]["L"], "report": rr["little"]["L"]}
        out["shift"].append({"cond": c, "seed": s, "wall": r["wall"], "cmp": cmp,
                             "all_same": all(v.get("same", True) for v in cmp.values()),
                             "alarms": g["alarms"], "operator": g["operator"], "errors": g["errors"]})
    for c, s, ta in SHIFT_STRESS:
        r = done.get(_key(["shift", c, s, ta]))
        if not r:
            continue
        g = r["res"]
        sm = ref["summary"]["saturated"]
        T_c = sm["T_c_model"]
        n_steady = sum(1 for t in g["fin_times"] if t > 300.0)
        out["stress"].append({"cond": c, "seed": s, "T_a": ta, "wall": r["wall"], **{k: g[k] for k in SHIFT_KEYS},
                              "alarms": g["alarms"], "operator": g["operator"], "errors": g["errors"],
                              "skill_fail": g["skill_fail"], "fin_interval": g["fin_interval"],
                              "series_backlog_max": g["series_backlog_max"],
                              "T_c_ref_saturated": T_c, "steady_rate": n_steady / 1500.0 * 60.0,
                              "machine_cap": 60.0 / T_c, "ratio_vs_machine": (n_steady / 1500.0) * T_c})
    fref = {(e["kind"], e["name"], e["seed"], e["nth"], e["f002"]): e for e in json.loads(REF_F002.read_text())["results"]}
    for v in F002_VERIFY:
        r = done.get(_key(["f002", *v]))
        if not r:
            continue
        g, rr = r["res"], fref[v]
        ks = ("outcome", "success", "n_correct", "makespan", "skills", "alarms", "operator", "pretouch")
        out["f002_verify"].append({"case": list(v), "wall": r["wall"],
                                   "same": {k: _same(g.get(k), rr.get(k)) for k in ks},
                                   "makespan": [g["makespan"], rr["makespan"]], "outcome": [g["outcome"], rr["outcome"]]})
    pairs = []
    for s in F002_NEW:
        a = done.get(_key(["f002", "t208d", "move", s, None, False]))
        b = done.get(_key(["f002", "t208d", "move", s, None, True]))
        if not (a and b):
            continue
        ov = [f.get("overlap_mm") for f in b["res"].get("faults", []) if isinstance(f, dict)]
        pairs.append({"seed": s, "old": a["res"]["outcome"], "new": b["res"]["outcome"],
                      "old_correct": a["res"].get("n_correct"), "new_correct": b["res"].get("n_correct"),
                      "n_items": b["res"].get("n_items"), "new_aborts": b["res"].get("pretouch"),
                      "new_operator": b["res"]["operator"], "old_operator": a["res"]["operator"],
                      "overlap_mm": ov, "makespan": [a["res"]["makespan"], b["res"]["makespan"]]})
    if pairs:
        from scipy.stats import binomtest

        c_old = Counter(p["old"] for p in pairs)
        c_new = Counter(p["new"] for p in pairs)
        b01 = sum(1 for p in pairs if p["old"] != "success" and p["new"] == "success")
        b10 = sum(1 for p in pairs if p["old"] == "success" and p["new"] != "success")
        p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
        out["f002_new"] = {"n": len(pairs), "old": dict(c_old), "new": dict(c_new), "discordant": [b01, b10],
                           "mcnemar_p": p, "pairs": pairs}
    return out


BAND_H = [0.0105, 0.011, 0.0115, 0.012, 0.0125, 0.013, 0.0135, 0.014]
OUT_BAND = ROOT / "docs" / "qa" / "data" / "2026-12-08_F002_band.json"


def band_job(a):
    from f002_report import SIGN

    from sixaxis.pretouch import push_trial

    cls, h = a
    r = push_trial(cls, h=h, push=(0.0, SIGN[cls] * 0.045), pretouch=True)
    keep = ("cls", "h", "h_push", "v_push", "v_stop", "latency", "contact", "f_max", "tilt_deg", "travel_mm",
            "travel_pred_mm", "gap_true_mm", "aborted", "stage", "overlap_mm", "stop_tau_ratio")
    return {k: r.get(k) for k in keep}


def band(procs: int):
    """F002 §5.1 的 h 網格在停止距離帶 9.3–12.8 mm 內沒有試驗；本探測在帶內細掃 h，
    檢查 s = v·t_lat + 停止行程（離散）以每次實測延遲預測接觸與否。"""
    from sixaxis.graspsim import WN
    from sixaxis.pretouch import latency_bounds, stop_travel_discrete

    js = [(c, h) for c in ("green", "blue", "red") for h in BAND_H]
    w = time.time()
    with Pool(procs) as p:
        rows = list(p.imap(band_job, js))
    lo, hi = latency_bounds()
    for r in rows:
        v = r["v_push"]
        if v is None:
            continue
        sd = stop_travel_discrete(v, WN)
        r["s_meas_mm"] = (v * r["latency"] + sd) * 1e3 if r["latency"] is not None else None
        r["s_lo_mm"], r["s_hi_mm"] = (v * lo + sd) * 1e3, (v * hi + sd) * 1e3
        hp = r["h_push"] * 1e3
        r["pred_contact"] = None if r["s_meas_mm"] is None else bool(hp < r["s_meas_mm"])
        r["agree"] = None if r["pred_contact"] is None else (r["pred_contact"] == bool(r["contact"]))
    res = {"numpy": np.__version__, "wn": WN, "latency_bounds": [lo, hi], "wall_s": time.time() - w, "rows": rows,
           "agree": sum(1 for r in rows if r.get("agree")), "n": sum(1 for r in rows if r.get("agree") is not None)}
    OUT_BAND.parent.mkdir(parents=True, exist_ok=True)
    OUT_BAND.write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    for r in rows:
        print(r["cls"], round(r["h_push"] * 1e3, 2), "v", round(r["v_push"], 3), "lat", r["latency"],
              "s_meas", r.get("s_meas_mm") and round(r["s_meas_mm"], 2), "band",
              round(r["s_lo_mm"], 1), round(r["s_hi_mm"], 1), "contact", r["contact"], "f", r["f_max"],
              "gap", r["gap_true_mm"], "agree", r.get("agree"))
    print("agree", res["agree"], "/", res["n"])


def main():
    if "--band" in sys.argv:
        band(int(sys.argv[sys.argv.index("--band") + 1]) if len(sys.argv) > sys.argv.index("--band") + 1 else 1)
        return
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    done = {}
    if RAW.exists():
        for ln in RAW.read_text().splitlines():
            if ln.strip():
                d = json.loads(ln)
                done[_key(d["job"])] = d
    todo = [j for j in jobs() if _key(j) not in done]
    print(f"{len(done)} cached, {len(todo)} to run", flush=True)
    w = time.time()
    if todo:
        with Pool(procs) as pool, RAW.open("a") as fh:
            for d in pool.imap_unordered(job, todo):
                done[_key(d["job"])] = d
                fh.write(json.dumps(d, default=float) + "\n")
                fh.flush()
                r = d["res"]
                tag = (f"fin {r['finished']} sorted {r['sorted']} alarms {len(r['alarms'])}"
                       if d["job"][0] == "shift" else f"{r['outcome']} {r.get('n_correct')}/{r.get('n_items')}")
                print(f"[{time.time() - w:7.1f}s] {d['job']} {tag} wall {d['wall']:.0f}s", flush=True)
    res = summarize(done)
    res["wall_total_s"] = time.time() - w
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "f002_new"}, indent=1, default=float,
                     ensure_ascii=False)[:6000])
    if res["f002_new"]:
        print({k: v for k, v in res["f002_new"].items() if k != "pairs"})


if __name__ == "__main__":
    main()
