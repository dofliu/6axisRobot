"""T609 實機驗證的現場工具（協定：docs/realrobot/PROTOCOL.md）。需 PYTHONPATH=.

new DIR [--robot ur5e] [--opening 85] [--width 50] [--mass 1.96] [--mu 0.3] [--seed 609]
    產生計畫（隨機順序、雜湊鎖定）、空白紀錄表、manifest、RTDE 配方，並證明 E1／E2／E5 的移動不會碰撞
check DIR [--only E2 E1R …]   檢查資料（缺漏、單位、格式、剔除理由）；現場每做完一組就跑
gate DIR                      E2 完成後：伺服延遲與頻寬是否允許做 E6D
force DIR                     E3M、E3C 完成後：每個比例要下的夾持力命令
analyse DIR [--out DIR]       全部完成後：report.md、analysis.json、summary.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sixaxis import realrobot as R
from sixaxis.realtwin import EXPECTED


def _fail(s: R.Session) -> None:
    print(f"資料檢查未通過（{len(s.errors)} 個錯誤）：")
    for e in s.errors[:30]:
        print("  ✗", e)
    sys.exit(1)


def cmd_new(a):
    d = Path(a.dir)
    if (d / "plan.csv").exists():
        sys.exit(f"{d} 已有計畫，不覆寫")
    st = R.Setup(robot=a.robot, opening_mm=a.opening, width_mm=a.width, grip_mass=a.mass, grip_mu=a.mu)
    plan = R.make_plan(st, a.seed)
    bad, v = R.check_paths(st, plan), R.tcp_speeds(st, plan)
    if bad:
        sys.exit(f"計畫中有可能碰撞的移動：{bad[:5]}")
    if max(v.values()) > st.speed_tcp:
        sys.exit(
            f"movej 的 TCP 速度 {max(v.values()):.3f} m/s 超過上限 {st.speed_tcp:g}；換 --seed 或降低 joint_speed"
        )
    R.write_session(d, st, a.seed)
    (d / "rtde_recipe.xml").write_text(R.rtde_recipe(), encoding="utf-8")
    print(f"{d}：{len(plan)} 次試驗，E1／E2／E5 的移動已證明無碰撞（工作台淨空的前提下）")
    print(f"TCP 最高速度 {max(v.values()):.3f} m/s（上限 {st.speed_tcp:g}）")
    print("接著填 manifest.json（日期、儀器不確定度、安全確認），再照 plan.csv 的 order 執行")


def cmd_check(a):
    s = R.load_session(a.dir, tuple(a.only) if a.only else None)
    for w in s.warnings:
        print("  ！", w)
    if s.errors:
        _fail(s)
    done = sum(t["done"] for t in s.trials.values())
    print(
        f"通過：{done} 次已執行、{len(s.trials) - done} 次未執行、{sum(t['exclude'] for t in s.trials.values())} 次剔除"
    )


def cmd_gate(a):
    s = R.load_session(a.dir, ("E2",))
    if s.errors:
        _fail(s)
    an = R.analyse(s, R.load_expected(EXPECTED, s.setup))
    for k in ("td_ms", "wn"):
        e = an["metrics"][k]
        print(
            f"{k} = {e['value']:.2f} [{e['lo']:.2f}, {e['hi']:.2f}]，容許 {e['band']} → {R.VERDICT_ZH[e['verdict']]}"
        )
    print("可以做 E6D" if R.gate_delay(an) else "不做 E6D：E6D 各列 done 留空、reason 填 gate_failed")


def cmd_force(a):
    s = R.load_session(a.dir, ("E3M", "E3C"))
    if s.errors:
        _fail(s)
    mu, g = R._mu(s.rows("E3M"))["value"], R._gain(s.rows("E3C"))["value"]
    print(f"μ = {mu:.3f}，力增益 = {g:.3f}")
    for x in R.E3F_RATIOS:
        print(f"  比例 {x:<5g} → 命令 {R.grip_command(x, s.setup.grip_mass, mu, g):.1f} N")


def summary_plot(an: dict, ex: dict, path) -> None:
    """每個指標的 95 % 區間，以容許帶換算到 0–1（帶外為超出）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"agree": "#2a78d6", "differ": "#e34948", "inconclusive": "#898781", "missing": "#c3c2b7"}
    ks = list(ex["metrics"])
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(ks) + 1.2))
    ax.axvspan(0, 1, color="#2a78d6", alpha=0.10, lw=0)
    for i, k in enumerate(ks):
        e, (lo, hi) = an["metrics"][k], ex["metrics"][k]["band"]
        y = len(ks) - 1 - i
        if e["value"] is None or not np.isfinite(e["value"]):
            ax.text(0.5, y, e["verdict"], ha="center", va="center", color="#52514e", fontsize=8)
            continue
        f = (
            (lambda v, lo=lo, hi=hi: (v - lo) / (hi - lo))
            if hi is not None
            else (lambda v, lo=lo: 1 - lo / max(v, 1e-9))
        )
        a, b, c = (np.clip(f(e[q]), -0.6, 1.6) for q in ("lo", "value", "hi"))
        ax.plot([a, c], [y, y], color=col[e["verdict"]], lw=3, solid_capstyle="round")
        ax.plot(b, y, "o", color=col[e["verdict"]], ms=7, mec="white", mew=1)
    ax.set_yticks(range(len(ks)), ks[::-1], fontsize=9)
    ax.set_xticks([0, 1], ["lower limit", "upper limit"])
    ax.set_xlim(-0.65, 1.65)
    ax.set_title(
        "95 % CI relative to tolerance band" + (" (SYNTHETIC DATA)" if an["synthetic"] else ""), fontsize=10
    )
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cmd_analyse(a):
    s = R.load_session(a.dir)
    if s.errors:
        _fail(s)
    ex = R.load_expected(EXPECTED, s.setup)
    an = R.analyse(s, ex)
    out = Path(a.out or a.dir)
    out.mkdir(parents=True, exist_ok=True)
    md = R.report_md(an, ex)
    (out / "report.md").write_text(md, encoding="utf-8")
    (out / "analysis.json").write_text(json.dumps(an, ensure_ascii=False, default=float), encoding="utf-8")
    summary_plot(an, ex, out / "summary.png")
    print(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("new")
    p.add_argument("dir")
    p.add_argument("--robot", default="ur5e", choices=sorted(R.ROBOTS))
    p.add_argument("--opening", type=float, default=85.0)
    p.add_argument("--width", type=float, default=50.0)
    p.add_argument("--mass", type=float, default=2.0)
    p.add_argument("--mu", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=609)
    p = sub.add_parser("check")
    p.add_argument("dir")
    p.add_argument("--only", nargs="*")
    for c in ("gate", "force"):
        sub.add_parser(c).add_argument("dir")
    p = sub.add_parser("analyse")
    p.add_argument("dir")
    p.add_argument("--out")
    a = ap.parse_args(argv)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
