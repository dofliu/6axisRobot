"""F011c 測試報告（JSON → Markdown）。敘述在 f011c_text.py，數值取自 JSON。

PYTHONPATH=.:scripts python3 scripts/f011c_write_md.py "<pytest 結果>"
"""

from __future__ import annotations

import json
import sys

import f011c_segment as S

NL, MD = "\n", S.DATA.parent / f"{S.TAG}.md"
K = [str(s) for s in S.SEEDS]


def ci(e: dict) -> str:
    return f"{e['diff']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}]"


def val_table(M: dict) -> str:
    C = M["compare"]
    rows = ["| 種子 | 舊環境 | 直接移植 | " + " | ".join({"end": "段末"}.get(p, p) for p in S.POINTS) + " | 後段平均 | 後段平均 − 直接移植 [95 % 區間] |", "|---:|" + "---:|" * (len(S.POINTS) + 4)]
    for k in K:
        rows.append(f"| {k} | {M['old_env_val'][k]:.3f} | {C['start'][k]:.3f} | " + " | ".join(f"{C['points'][p][k]:.3f}" for p in S.POINTS)
                    + f" | **{C['late']['mean'][k]:.3f}** | {ci(C['late']['chain'][k])} |")
    m = lambda d: sum(d[k] for k in K) / 3  # noqa: E731
    rows.append(f"| **平均** | {m(M['old_env_val']):.3f} | {m(C['start']):.3f} | " + " | ".join(f"{m(C['points'][p]):.3f}" for p in S.POINTS) + f" | **{m(C['late']['mean']):.3f}** | **{ci(C['late']['pooled'])}** |")
    return NL.join(rows)


def test_table(M: dict) -> str:
    G, R, T = M["groups"], M["ratio"], M["test"]
    rows = ["| 種子 | 策略 | 成功率 | 對直接移植的差 [95 % 區間] | 超速回合 | 力矩飽和的控制步 | 平均週期 [s] | 有效產能 [件/h] | 對腳本 |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in K:
        for run, nm in (("start", "直接移植"), ("end", "續訓後，段末"), ("best", "續訓後，段內最佳")):
            g = G[f"test/{run}_s{k}"]
            rows.append(f"| {k} | {nm} | {g['success']['rate']:.3f} | {'—' if run == 'start' else ci(T[run]['chain'][k])} | {g['over']['k']}/200 | {100 * g['sat_frac']:.2f} % | {g['t_cycle']:.2f} | {g['rate_strict']:.0f} | "
                        f"{R[run]['rate_strict']['per'][f'{run}_s{k}']:.2f} |")
    g = G["test/scripted"]
    rows.append(f"| — | 腳本基準 | {g['success']['rate']:.3f} | — | {g['over']['k']}/200 | {100 * g['sat_frac']:.2f} % | {g['t_cycle']:.2f} | {g['rate_strict']:.0f} | 1.00 |")
    return NL.join(rows)


def curve_table(M: dict) -> str:
    rows = ["| 種子 | " + " | ".join(f"+{10 * (i + 1)}k" for i in range(11)) + " |", "|---:|" + "---:|" * 11]
    for s in S.SEEDS:
        c = {p["timesteps"]: p["success_rate"] for p in M["curve"][str(s)]}
        t0 = -(-S.T0[s] // 10_000) * 10_000
        rows.append(f"| {s} | " + " | ".join(f"{c[t0 + 10_000 * (i + 1)]:.2f}" for i in range(11)) + " |")
    return NL.join(rows)


def main() -> None:
    from f011c_text import body

    p = S.DATA / f"{S.TAG}.json"
    M = json.loads(p.read_text())
    if len(sys.argv) > 1:
        M["pytest"] = sys.argv[1]
        p.write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")))
    MD.write_text(body(M), encoding="utf-8")
    print(MD, len(MD.read_text()))


if __name__ == "__main__":
    main()
