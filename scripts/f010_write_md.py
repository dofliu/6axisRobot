"""F010 測試報告（JSON → Markdown）。數值與判定句由 JSON 產生。

PYTHONPATH=.:scripts python3 scripts/f010_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import f010_report as F
import numpy as np

from sixaxis import compare as C

NL = "\n"
MD = F.DATA.parent / f"{F.TAG}.md"
CAUSE = {"close-impact": "閉合撞擊", "open": "張開", "tool-env": "夾爪–台面／障礙物", "link-env": "連桿–環境", "obj-env": "夾爪–台面上的物件",
         "tool-obj": "夾爪–離台的物件", "free": "自由空間"}
PHASE = {"pre": "尚未抓住", "held": "持握中", "post": "抓過後鬆開／掉落", "done": "首次成功後"}
JN = {"J1": "成功率排序（McNemar 方向與顯著性）", "J2": "reach 的 RL 可用（配對差下界 ≥ −0.05）",
      "J3": "RL 成功時週期較短", "J4": "最佳 RL 的有效產能高於傳統"}
TESTED = [(t, n) for t in ("pick", "place", "randplace") for n in C.RL_MODELS[t]]


def sg(x: float, n: int = 3) -> str:
    return f"{x:+.{n}f}".replace("-", "−")


def r3(e: dict | None) -> str:
    return "—" if e is None else f"{e['rate']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}]"


def pv(p: float) -> str:
    return "1" if p > 0.9995 else f"{p:.3g}"


def ci(e: dict) -> str:
    return f"{sg(e['diff'])} [{sg(e['lo'])}, {sg(e['hi'])}]"


def dist(d: dict, names: dict, top: int = 3) -> str:
    it = sorted(d.items(), key=lambda x: -x[1])
    s = "、".join(f"{names.get(k, k)} {v}" for k, v in it[:top])
    return s + (f"、其他 {sum(v for _, v in it[top:])}" if len(it) > top else "")


def iter_rows(M: dict, g: str):
    for t in C.TASKS:
        for n, s in M["summary"][g].get(t, {}).items():
            yield t, n, s


def tag(t: str, n: str) -> str:
    return f"**{n}**（傳統）" if n == C.TRAD[t] else f"`{n}`"


def over_table(M: dict, g: str) -> str:
    rows = ["| 任務 | 方法 | 超限回合 [Wilson 95 %] | 首次成功前即超限 | 峰值中位／p95／最大 [deg/s] | 事件數 | 第一事件長度中位／最長連續 [ms] | 參考速度最大 [deg/s] |",
            "|---|---|---|---:|---|---:|---|---:|"]
    for t, n, s in iter_rows(M, g):
        ev = "—" if s["event_ms_median"] is None else f"{s['event_ms_median']:.0f}／{s['event_ms_max']:.0f}"
        rows.append(f"| {t} | {tag(t, n)} | {s['over']['k']}/{s['over']['n']}　{r3(s['over'])} | {s['over_cycle']['k']} | "
                    f"{s['peak_median']:.0f}／{s['peak_p95']:.0f}／{s['peak_max']:.0f} | {s['n_events']} | {ev} | {s['ref_peak_max']:.0f} |")
    return NL.join(rows)


def cause_table(M: dict, g: str) -> str:
    rows = ["| 任務 | 方法 | 超限回合 | 第一個事件的原因 | 發生階段 | 關節 | 成功回合中超限 | 失敗回合中超限 |", "|---|---|---:|---|---|---|---:|---:|"]
    for t, n, s in iter_rows(M, g):
        f = s["first"]
        if not f["n"]:
            continue

        def frac(e):
            return "—" if e is None else f"{e['k']}/{e['n']}"

        j = {f"q{k}": v for k, v in f["joint"].items()}
        rows.append(f"| {t} | {tag(t, n)} | {f['n']} | {dist(f['cause'], CAUSE)} | {dist(f['phase'], PHASE)} | {dist(j, {})} | "
                    f"{frac(s['over_in_success'])} | {frac(s['over_in_fail'])} |")
    return NL.join(rows)


def pooled_first(M: dict, g: str, keys) -> dict:
    out: dict = {"n": 0, "cause": {}, "joint": {}, "phase": {}, "ref_over": 0, "sat": 0}
    for t, n in keys:
        f = M["summary"][g][t][n]["first"]
        for k in ("n", "ref_over", "sat"):
            out[k] += f[k]
        for k in ("cause", "joint", "phase"):
            for a, v in f[k].items():
                out[k][a] = out[k].get(a, 0) + v
    return out


def strict_table(M: dict) -> str:
    rows = ["| 任務 | 方法 | 原成功率 | 超限即失敗 [Wilson 95 %] | 對傳統：原判定（傳成 RL 敗／傳敗 RL 成，p） | 對傳統：超限即失敗（同左） | 差 RL − 傳統（超限即失敗） |",
            "|---|---|---:|---|---|---|---|"]
    for t, n, s in iter_rows(M, "t207"):
        a = f"| {t} | {tag(t, n)} | {s['success']['rate']:.3f} | {r3(s['strict'])} | "
        if n == C.TRAD[t]:
            rows.append(a + "— | — | — |")
            continue
        P = M["paired"]["t207"][t][n]["episode"]

        def mc(c):
            m = c["mcnemar"]
            return f"{m['n10']}／{m['n01']}，{pv(m['p'])}"

        rows.append(a + f"{mc(P['orig'])} | {mc(P['strict'])} | {ci(P['strict'])} |")
    return NL.join(rows)


def j3_text(J: dict) -> str:
    v = J["J3"]
    ok, bad = [k for k in v if v[k]["hold"]], [k for k in v if v[k]["hold"] is False]
    und = [k for k in v if v[k]["hold"] is None]
    s = f"{len(ok)} 個維持"
    if ok:
        r = [v[k]["ratio"] for k in ok]
        s += f"（週期比 {min(r):.2f}–{max(r):.2f}）"
    if bad:
        s += "；翻轉：" + "、".join(bad)
    if und:
        s += "；無法判定（兩者皆成功 < 20）：" + "、".join(f"{k}（n = {v[k]['n']}）" for k in und)
    return s


def judge_table(M: dict, g: str) -> str:
    J = M["judge"][g]
    flips = [f"{k}（{v['orig']:+d} → {v['strict']:+d}）".replace("-", "−") for k, v in J["J1"].items() if not v["hold"]]
    d1 = f"{sum(v['hold'] for v in J['J1'].values())}/{len(J['J1'])} 個模型維持" + (f"；翻轉：{'、'.join(flips)}" if flips else "")
    d2 = "、".join(f"{n} {ci(v)}" for n, v in J["J2"].items()) or "（未做反事實：reach 沒有夾爪）"
    d4 = "、".join(f"{t} {v['ratio_orig']:.2f} → {v['ratio_strict']:.2f}×" for t, v in J["J4"].items())
    det = {"J1": d1, "J2": d2, "J3": j3_text(J), "J4": d4}
    res = {k: "維持" if J["hold"][k] else "**改變**" for k in det}
    if not J["J2"]:
        res["J2"] = "—"
    if J["hold"]["J3"] and any(x.startswith("J3") for x in J["undecided"]):
        res["J3"] = "部分無法判定"
    return NL.join(["| 項目 | T207 的結論 | 重算結果 | 判定 |", "|---|---|---|---|", *[f"| {k} | {JN[k]} | {det[k]} | {res[k]} |" for k in det]])


def sens_table(M: dict) -> str:
    rows = ["| 任務 | 方法 | 原判定 | 主要判定 | 只看首次成功前 | ≥ 1.5× | ≥ 2× | 連續 > 4 ms | > 10 ms | > 20 ms |", "|---|---|" + "---:|" * 8]
    for g in ("t207", "t602"):
        for t, n, s in iter_rows(M, g):
            if t == "reach":
                continue
            S = M["sensitivity"][g][t][n]
            v = [s["success"]["rate"], s["strict"]["rate"], S["cycle"], S["alpha"]["1.5"], S["alpha"]["2.0"], *S["min_ms"].values()]
            rows.append(f"| {t} | {tag(t, n)} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    return NL.join(rows)


def slow_table(M: dict) -> str:
    rows = ["| 任務 | 方法 | 超限回合：原模型 → 限速 | 峰值中位 [deg/s] | 原成功率 → 限速後成功率 | 超限即失敗：原模型 → 限速 | 限速後對傳統（傳成 RL 敗／傳敗 RL 成，p） |",
            "|---|---|---|---|---|---|---|"]
    for t, n, s in iter_rows(M, "slow"):
        a = M["summary"]["t207"][t][n]
        P = M["paired"]["slow"].get(t, {}).get(n)
        mc = "—"
        if P:
            m = P["episode"]["strict"]["mcnemar"]
            mc = f"{m['n10']}／{m['n01']}，{pv(m['p'])}"
        rows.append(f"| {t} | {tag(t, n)} | {a['over']['k']} → {s['over']['k']} | {a['peak_median']:.0f} → {s['peak_median']:.0f} | "
                    f"{a['success']['rate']:.3f} → {s['success']['rate']:.3f} | {a['strict']['rate']:.3f} → {s['strict']['rate']:.3f} | {mc} |")
    return NL.join(rows)


def close_table(M: dict) -> str:
    rows = ["| 任務 | 方法 | 第一次閉合的偏心量中位／p95 [mm] | 手指速度中位 [m/s] | 閉合後 100 ms 峰值中位 [deg/s] | 偏心量 vs 峰值 Spearman ρ（p） |", "|---|---|---|---:|---:|---|"]
    for t, n, s in iter_rows(M, "t207"):
        c = s["close"]
        if c:
            rows.append(f"| {t} | {tag(t, n)} | {c['y_median']:.1f}／{c['y_p95']:.1f} | {c['v_median']:.2f} | {c['peak_median']:.0f} | "
                        f"{sg(c['rho'], 2)}（{pv(c['p'])}） |")
    return NL.join(rows)


def bench_table(M: dict) -> str:
    B = M["bench"]["rows"]
    ys = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 14.0]
    rows = ["| 手指速度上限 | 實際撞擊速度 [m/s] | " + " | ".join(f"y = {y:g}" for y in ys) + " |", "|---|---:|" + "---:|" * len(ys)]
    for v in F.BENCH_V:
        r = {x["y_mm"]: x for x in B if x["v_max"] == v}
        rows.append(f"| {'無（原模型）' if v is None else f'{v:g} m/s'} | {max(x['v_finger'] for x in r.values()):.2f} | " + " | ".join(
            f"{'**' if r[y]['over'] else ''}{r[y]['peak']:.0f}{'**' if r[y]['over'] else ''}" for y in ys) + " |")
    return NL.join(rows)


def fine_table(M: dict) -> str:
    rows = ["| 任務 | 方法 | 超限回合：2 ms → 1 ms | 峰值中位 [deg/s] | 成功率 |", "|---|---|---|---|---|"]
    for t, n, s in iter_rows(M, "fine"):
        a = M["summary"]["t207"][t][n]
        rows.append(f"| {t} | {tag(t, n)} | {a['over']['k']} → {s['over']['k']} | {a['peak_median']:.0f} → {s['peak_median']:.0f} | "
                    f"{a['success']['rate']:.3f} → {s['success']['rate']:.3f} |")
    return NL.join(rows)


def control_step_view(M: dict) -> tuple[int, int, int]:
    """place 的 4 個 RL 策略（T207 最佳、T602 2× 三條鏈）：（超限回合數、第一事件長度中位 [ms]、
    若只在每個 50 ms 控制步結束時取樣，前 3 個事件中至少一個會被看到的回合數）。"""
    rows = [*M["results"]["t207"]["place"]["sac_place_demo_s1"], *(r for v in M["results"]["t602"]["place"].values() for r in v)]
    rows = [r["speed"]["events"] for r in rows if r["speed"]["over"]]

    def hit(e) -> bool:  # 事件涵蓋的取樣時刻 t … t + ms − 2 ms 內是否有 50 ms 的整數倍
        a = int(round(1e3 * e["t"]))
        return (a + int(round(e["ms"])) - 2) // 50 * 50 >= a

    return len(rows), int(np.median([ev[0]["ms"] for ev in rows])), sum(any(hit(e) for e in ev) for ev in rows)


if __name__ == "__main__":
    import f010_text

    M = json.loads((F.DATA / f"{F.TAG}.json").read_text())
    MD.write_text(f010_text.render(M, sys.argv[1] if len(sys.argv) > 1 else M.get("pytest", "")), encoding="utf-8")
    print(MD, len(MD.read_text()))
