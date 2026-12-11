"""T401 測試分層：量測各層時間、提出分界、產生圖與動畫（數字全部取自實際 pytest 執行）。

用法（repo 根目錄）：
  PYTHONPATH=. python3 scripts/t401_tiers.py --baseline <junit.xml> [--baseline-wall S]
      解析一次「未分層」全套執行的 junit XML（pytest --junitxml），記錄逐項耗時（setup＋call＋teardown）
  PYTHONPATH=. python3 scripts/t401_tiers.py --propose <junit.xml> [--slow-s 3]
      列出耗時 ≥ slow-s 卻不在 slow/model 層的測試（新增測試後檢查分層用）
  PYTHONPATH=. python3 scripts/t401_tiers.py --run fast slow model
      依序（單行程）執行 python3 -m pytest -m <tier>，量牆鐘、解析 junit 與 model 層屬性，寫入 JSON
  PYTHONPATH=<numpy 目錄>:. python3 scripts/t401_tiers.py --regress
      不經 pytest 跑 model 層同種子回歸，結果以 numpy 版本為鍵（判斷翻轉來源）
  PYTHONPATH=. python3 scripts/t401_tiers.py --plots
      由 JSON 畫圖與動畫（docs/media/<TAG>_*.png、.mp4、.gif）

結果寫 docs/test-reports/data/<TAG>.json（TAG 預設 2026-12-11_T401，可用環境變數 T401_TAG 改）。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = os.environ.get("T401_TAG", "2026-12-11_T401")
DATA = ROOT / "docs" / "test-reports" / "data"
MEDIA = ROOT / "docs" / "media"
OUT = DATA / f"{TAG}.json"
TIERS = ("fast", "slow", "model")
COLORS = {"fast": "#2a9d8f", "slow": "#e76f51", "model": "#6a4c93"}


def _nodeid(tc) -> str:
    cls, name = tc.get("classname", ""), tc.get("name", "")
    parts = cls.split(".")
    # tests.test_x（模組層函式）或 tests.test_x.TestCls（類別方法）
    mod = [p for p in parts if p.startswith("test_")]
    if not mod:
        return f"{cls}::{name}"
    i = parts.index(mod[0])
    path = "/".join(parts[: i + 1]) + ".py"
    rest = parts[i + 1:]
    return "::".join([path, *rest, name])


def parse_junit(path: Path) -> list[dict]:
    """junit XML → [{nodeid, time, outcome, props}]；time 為 setup＋call＋teardown（junit_duration_report 預設 total）。"""
    rows = []
    for tc in ET.parse(path).getroot().iter("testcase"):
        outcome = "passed"
        for tag in ("failure", "error", "skipped"):
            if tc.find(tag) is not None:
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                break
        props = {p.get("name"): p.get("value") for p in tc.iter("property")}
        rows.append({"nodeid": _nodeid(tc), "time": float(tc.get("time", 0.0)), "outcome": outcome, "props": props})
    return rows


def _load() -> dict:
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def _save(d: dict) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=1))


def _env() -> dict:
    import numpy

    info = {"python": platform.python_version(), "numpy": numpy.__version__, "cpus": os.cpu_count(),
            "machine": platform.machine()}
    try:
        import pybullet  # noqa: F401
        import torch

        info["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        pass
    return info


def _git() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "?"


def _module(nodeid: str) -> str:
    return nodeid.split("::")[0].removeprefix("tests/")


def baseline(xml: Path, wall: float | None) -> None:
    rows = parse_junit(xml)
    d = _load()
    d["baseline"] = {"git": _git(), "env": _env(), "wall_s": wall, "n": len(rows),
                     "sum_s": sum(r["time"] for r in rows),
                     "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in
                                  ("passed", "failed", "error", "skipped")},
                     "tests": {r["nodeid"]: round(r["time"], 3) for r in rows}}
    _save(d)
    t = sorted(rows, key=lambda r: -r["time"])
    print(f"{len(rows)} 項、合計 {d['baseline']['sum_s']:.1f} s；最慢 10 項：")
    for r in t[:10]:
        print(f"  {r['time']:8.1f}  {r['nodeid']}")


def propose(xml: Path, slow_s: float) -> None:
    tiers = _collect_tiers()
    rows = parse_junit(xml)
    bad = [(r["time"], r["nodeid"]) for r in rows if r["time"] >= slow_s and tiers.get(r["nodeid"]) == "fast"]
    fast_sum = sum(r["time"] for r in rows if tiers.get(r["nodeid"]) == "fast")
    print(f"fast 層（依目前標記）在此執行的測試時間合計 {fast_sum:.1f} s")
    for t, k in sorted(bad, reverse=True):
        print(f"  ≥ {slow_s:g} s 但在 fast 層：{t:7.1f}  {k}")
    if not bad:
        print("  無：分層與量測一致")


def _collect_tiers() -> dict:
    tmp = DATA / f".{TAG}_tiers.json"
    env = dict(os.environ, SIXAXIS_TIER_DUMP=str(tmp))
    subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                   env=env, capture_output=True, check=True)
    tiers = json.loads(tmp.read_text())
    tmp.unlink()
    return tiers


def run(tiers: list[str], key: str | None = None) -> None:
    d = _load()
    d.setdefault("runs", {})
    if key is None:
        d["tiers"] = _collect_tiers()
        d["git"], d["env"] = _git(), _env()
    for tier in tiers:
        xml = DATA / f".{TAG}_{tier}.xml"
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", tier, f"--junitxml={xml}"]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        rows = parse_junit(xml)
        xml.unlink()
        tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        rec = {"cmd": " ".join(["python3", "-m", "pytest", "-m", tier]), "returncode": p.returncode,
               "wall_s": wall, "summary": tail, "n": len(rows), "sum_s": sum(r["time"] for r in rows),
               "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in ("passed", "failed", "error", "skipped")},
               "tests": {r["nodeid"]: round(r["time"], 3) for r in rows}}
        sec = p.stdout.split("T401 測試分層")
        rec["terminal_summary"] = sec[-1].strip().splitlines()[1:8] if len(sec) > 1 else []
        if tier == "model":
            rec["props"] = {r["nodeid"]: {k: v for k, v in r["props"].items() if k != "tier"} for r in rows
                            if len(r["props"]) > 1}
        rec["numpy"] = _env()["numpy"]
        d["runs"][key or tier] = rec
        _save(d)
        print(f"{tier}: rc={p.returncode} wall {wall:.1f} s、{tail}", flush=True)


# ---- 圖與動畫 -----------------------------------------------------------------------------------
def plots() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    d = _load()
    tiers, runs, base = d["tiers"], d["runs"], d["baseline"]
    MEDIA.mkdir(parents=True, exist_ok=True)
    slow_s = d.get("slow_s", 3.0)

    # 1) 逐項耗時（未分層基準執行），依層著色
    items = sorted(((t, k) for k, t in base["tests"].items()), reverse=True)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=110)
    xs = np.arange(len(items))
    for tier in TIERS:
        idx = [i for i, (_, k) in enumerate(items) if tiers.get(k) == tier]
        ax.scatter(xs[idx], [max(items[i][0], 1e-3) for i in idx], s=9, color=COLORS[tier],
                   label=f"{tier}（{len(idx)} 項）")
    ax.axhline(slow_s, color="k", ls="--", lw=0.8)
    ax.text(len(items) * 0.62, slow_s * 1.25, f"分界 {slow_s:g} s", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("測試（依耗時排序）")
    ax.set_ylabel("耗時 setup+call+teardown [s]")
    ax.set_title(f"未分層全套執行逐項耗時（{base['n']} 項、合計 {base['sum_s']:.0f} s）")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_durations.png")
    plt.close(fig)

    # 2) 各層牆鐘 vs 預算、與測試時間合計
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=110)
    names = [t for t in TIERS if t in runs]
    wall = [runs[t]["wall_s"] / 60 for t in names]
    bars = ax.barh(names, wall, color=[COLORS[t] for t in names])
    for b, t in zip(bars, names, strict=True):
        r = runs[t]
        ax.text(b.get_width() + 0.2, b.get_y() + b.get_height() / 2,
                f"{r['wall_s'] / 60:.1f} 分（{r['outcomes']['passed']} passed"
                + (f"、{r['outcomes']['skipped']} skipped" if r["outcomes"]["skipped"] else "") + "）",
                va="center", fontsize=9)
    ax.axvline(5, color="k", ls="--", lw=0.8)
    ax.text(5.1, 2.35, "fast 上限 5 分", fontsize=8)
    ax.set_xlabel("牆鐘 [分鐘]（單行程、含收集與匯入）")
    ax.set_xlim(0, max(wall) * 1.45)
    ax.invert_yaxis()
    ax.set_title("各層執行時間")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_tiers.png")
    plt.close(fig)

    # 3) 每個測試模組的層組成（測試時間）
    mods: dict[str, dict[str, float]] = {}
    for k, t in base["tests"].items():
        mods.setdefault(_module(k), {x: 0.0 for x in TIERS})[tiers.get(k, "fast")] += t
    order = sorted(mods, key=lambda m: -sum(mods[m].values()))[:25]
    fig, ax = plt.subplots(figsize=(8.5, 6.4), dpi=110)
    left = np.zeros(len(order))
    for tier in TIERS:
        v = np.array([mods[m][tier] for m in order])
        ax.barh(order, v, left=left, color=COLORS[tier], label=tier)
        left += v
    ax.invert_yaxis()
    ax.set_xlabel("測試時間 [s]（未分層基準執行）")
    ax.set_title("耗時前 25 個測試模組的分層組成")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_modules.png")
    plt.close(fig)

    # 4) model 層：同種子回歸（報告 vs numpy 2.4.6／2.5.3 重跑）
    R = d.get("regress", {})
    if "2.5.3" in R and "2.4.6" in R:
        keys = list(R["2.5.3"])
        fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=110)
        y = np.arange(len(keys))
        h = 0.27
        ax.barh(y - h, [R["2.5.3"][k]["ref"] for k in keys], height=h, color="#bbbbbb", label="報告紀錄（同種子）")
        ax.barh(y, [R["2.4.6"][k]["got"] for k in keys], height=h, color="#8ab17d", label="重跑 numpy 2.4.6")
        ax.barh(y + h, [R["2.5.3"][k]["got"] for k in keys], height=h, color=COLORS["model"], label="重跑 numpy 2.5.3")
        for i, k in enumerate(keys):
            a46, a53 = len(R["2.4.6"][k]["flips"]), len(R["2.5.3"][k]["flips"])
            top = max(R["2.5.3"][k]["ref"], R["2.5.3"][k]["got"], R["2.4.6"][k]["got"])
            ax.text(top + 0.3, i, f"翻轉 {a46}／{a53}", va="center", fontsize=7.5)
        ax.set_yticks(y, keys, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 24)
        ax.set_xlabel("成功數 / 20（種子 1000–1019）；右側標示相對報告的翻轉回合數（2.4.6／2.5.3）")
        ax.set_title("model 層同種子回歸：報告 vs 兩個 numpy 版本")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(MEDIA / f"{TAG}_model_regression.png")
        plt.close(fig)

    animate(d)


def animate(d: dict) -> None:
    """執行重播：三層依實際逐項耗時累積的時間軸（x＝牆鐘、每列一層），fast 層對照 5 分鐘上限。"""
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt
    import numpy as np

    runs = d["runs"]
    names = [t for t in TIERS if t in runs]
    seqs = {t: np.cumsum([0.0] + list(runs[t]["tests"].values())) for t in names}
    T = max(s[-1] for s in seqs.values())
    nfr, fps = 90, 15
    frames = []
    for f in range(nfr + 1):
        tnow = T * (f / nfr) ** 1.6  # 前段放慢，看得到 fast 層
        fig, ax = plt.subplots(figsize=(8, 3.2), dpi=90)
        for i, t in enumerate(names):
            s = seqs[t]
            k = int(np.searchsorted(s, tnow, side="right")) - 1
            done = min(k, len(s) - 1)
            ax.barh(i, min(tnow, s[-1]) / 60, color=COLORS[t], height=0.55)
            ax.text(min(tnow, s[-1]) / 60 + 0.3, i,
                    f"{t}: {done}/{len(s) - 1} 項" + (" ✓" if tnow >= s[-1] else ""), va="center", fontsize=9)
        ax.axvline(5, color="k", ls="--", lw=0.8)
        ax.text(5.15, len(names) - 0.55, "fast 上限 5 分", fontsize=8)
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlim(0, T / 60 * 1.3)
        ax.set_xlabel("測試時間 [分鐘]")
        ax.set_title(f"T401 分層執行重播（t = {tnow / 60:5.1f} 分）")
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    frames += [frames[-1]] * fps
    imageio.mimsave(MEDIA / f"{TAG}.mp4", frames, fps=fps, macro_block_size=1)
    imageio.mimsave(MEDIA / f"{TAG}.gif", frames[::2], duration=2 / fps, loop=0)


def regress(out_key: str | None = None) -> None:
    """在目前的 numpy 版本下跑 tests/test_models.py 的同種子回歸（不經 pytest），逐模型記錄翻轉種子。
    用來判斷翻轉是否來自 numpy 版本：例如 PYTHONPATH=<numpy 2.4.6 目錄>:. 執行。"""
    import numpy
    import torch

    sys.path.insert(0, str(ROOT / "tests"))
    import test_models as TM

    from sixaxis import compare as C

    torch.set_num_threads(1)
    res = {}
    for task, name, src in TM.CASES:
        ref = TM._ref(src, task, name)
        env, pol = C.make(task, name)
        got = {s: bool(C.run_compare_episode(task, env, pol, s)["success"]) for s in TM.SEEDS}
        env.close()
        res[f"{task}-{name}"] = {"ref": sum(ref.values()), "got": sum(got.values()),
                                 "flips": [s for s in TM.SEEDS if got[s] != ref[s]]}
        print(f"{task}-{name}: {res[f'{task}-{name}']}", flush=True)
    d = _load()
    d.setdefault("regress", {})[out_key or numpy.__version__] = res
    _save(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--baseline-wall", type=float)
    ap.add_argument("--propose", type=Path)
    ap.add_argument("--slow-s", type=float, default=3.0)
    ap.add_argument("--run", nargs="*", choices=TIERS)
    ap.add_argument("--key", help="--run 單一層時結果存放的鍵（例如 model_np246）")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--regress", action="store_true", help="同種子回歸（不經 pytest），結果以 numpy 版本為鍵")
    a = ap.parse_args()
    if a.baseline:
        baseline(a.baseline, a.baseline_wall)
    if a.propose:
        propose(a.propose, a.slow_s)
    if a.run:
        run(a.run, a.key)
    if a.regress:
        regress()
    if a.plots:
        plots()


if __name__ == "__main__":
    main()
