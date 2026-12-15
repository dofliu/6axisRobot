"""T403 媒體：三個範例的實際執行動畫（範例腳本 --video）＋片頭字卡合成 → docs/media/2026-12-16_T403.mp4/.gif、
關鍵畫面 PNG、範例 1 關節曲線、範例 2 技能時間軸（「然後」vs「同時」）、範例 3 成功率與 Wilson 區間、手冊可驗證項目統計。

用法：PYTHONPATH=. python3 scripts/t403_media.py            # 執行範例（3 行程平行，約 4 分鐘；已有影片則略過）＋合成＋圖
      PYTHONPATH=. python3 scripts/t403_media.py --videos   # 只執行範例產生原始影片
      PYTHONPATH=. python3 scripts/t403_media.py --plots    # 只重畫圖（讀 data/t403_runs/ 與報告 JSON）
需先執行 scripts/t403_report.py（圖表讀 docs/test-reports/data/2026-12-16_T403.json 與 data/t403_runs/）。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAG = "2026-12-16_T403"
MEDIA = ROOT / "docs/media"
RUNS = ROOT / "data/t403_runs"
DATA = ROOT / "docs/test-reports/data" / f"{TAG}.json"
CJK = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
W, H, BAR = 960, 440, 44  # 合成畫面：上方說明列 BAR、內容區 W×(H−BAR)
FPS = 20

SEGMENTS = [
    ("ex1", ["examples/ex1_json_commands.py", "--no-errors"],
     "範例 1　JSON 指令程式 → dry-run → 物理取放", "python3 examples/ex1_json_commands.py",
     "8 道指令（move_j/move_l/move_c/grip/release），1 kHz 計算力矩控制；放置誤差 XY 0.46 mm"),
    ("ex2", ["examples/ex2_high_level_order.py"],
     "範例 2　一句高階指令 → 規劃 → 行為樹執行", "python3 examples/ex2_high_level_order.py",
     "「把紅色物件放到料箱 A，然後幫 CNC 上料 3 件」：分類 1、上料 3、下料 3，相機盤點＝預期（5 倍速）"),
    ("ex3", ["examples/ex3_rl_train_eval.py", "--n", "1"],
     "範例 3　RL 取放策略 vs 腳本基準", "python3 examples/ex3_rl_train_eval.py",
     "左：SAC＋示範（T204 最佳）、右：腳本有限狀態機；同一測試種子 1000"),
]


def font(sz):
    try:
        return ImageFont.truetype(CJK, sz)
    except OSError:
        return ImageFont.load_default()


def run_examples():
    RUNS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    procs = []
    for key, args, *_ in SEGMENTS:
        cmd = [sys.executable, *args, "--video", str(RUNS / f"{key}_video.mp4"), "--json", str(RUNS / f"{key}_video.json")]
        procs.append((key, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True)))
    for key, p in procs:
        out, _ = p.communicate()
        (RUNS / f"{key}_video.txt").write_text(out, encoding="utf-8")
        print(key, "rc", p.returncode)
        assert p.returncode == 0, out[-2000:]


def fit(frame: np.ndarray) -> np.ndarray:
    """縮放到內容區（保持比例、置中、深色底）。"""
    im = Image.fromarray(np.asarray(frame)[..., :3])
    s = min(W / im.width, (H - BAR) / im.height)
    im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    can = Image.new("RGB", (W, H - BAR), (24, 28, 36))
    can.paste(im, ((W - im.width) // 2, (H - BAR - im.height) // 2))
    return np.asarray(can)


def bar(title: str, right: str) -> np.ndarray:
    im = Image.new("RGB", (W, BAR), (20, 24, 32))
    d = ImageDraw.Draw(im)
    d.text((12, 11), title, fill=(255, 220, 120), font=font(18))
    f = font(14)
    d.text((W - 12 - d.textlength(right, font=f), 14), right, fill=(150, 190, 255), font=f)
    return np.asarray(im)


def card(title: str, cmd: str, desc: str) -> np.ndarray:
    im = Image.new("RGB", (W, H), (24, 28, 36))
    d = ImageDraw.Draw(im)
    d.text((48, 120), title, fill=(255, 220, 120), font=font(30))
    d.rectangle([48, 190, W - 48, 236], fill=(12, 14, 18))
    d.text((64, 200), "$ PYTHONPATH=. " + cmd, fill=(150, 230, 150), font=font(18))
    d.text((48, 268), desc, fill=(225, 228, 232), font=font(16))
    d.text((48, 380), "T403 使用手冊 docs/MANUAL.md　（畫面為範例腳本 --video 的實際模擬）", fill=(150, 155, 165), font=font(14))
    return np.asarray(im)


def compose():
    frames, keys = [], {}
    intro = Image.new("RGB", (W, H), (24, 28, 36))
    d = ImageDraw.Draw(intro)
    d.text((48, 110), "6axisRobot 使用手冊與範例（T403）", fill=(255, 220, 120), font=font(34))
    lines = ["安裝 → 下達 JSON 指令 → 跑工廠任務 → 高階指令與主動判斷 → 訓練／評估 RL → 讀報告",
             "三個範例都可直接執行，手冊中的輸出由 tests/test_manual.py、tests/test_examples.py 重新執行逐行比對"]
    for i, ln in enumerate(lines):
        d.text((48, 190 + 34 * i), ln, fill=(225, 228, 232), font=font(17))
    frames += [np.asarray(intro)] * (FPS * 3)
    for key, _, title, cmd, desc in SEGMENTS:
        frames += [card(title, cmd, desc)] * int(FPS * 2.5)
        vid = imageio.mimread(RUNS / f"{key}_video.mp4", memtest=False)
        if key == "ex1":  # 25 fps 擷取（40 ms）→ 以 20 fps 播放 = 0.8 倍速；改為每 5 幀丟 1 幀維持實際速度
            vid = [f for i, f in enumerate(vid) if i % 5 != 4]
        speed = {"ex1": "實際速度", "ex2": "5 倍速（每 0.25 s 模擬一幀）", "ex3": "實際速度（20 Hz 策略步）"}[key]
        top = bar(title, speed)
        seg = [np.vstack([top, fit(f)]) for f in vid]
        keys[key] = seg[int(len(seg) * {"ex1": 0.62, "ex2": 0.45, "ex3": 0.55}[key])]
        frames += seg + [seg[-1]] * FPS
    MEDIA.mkdir(parents=True, exist_ok=True)
    mp4 = MEDIA / f"{TAG}.mp4"
    imageio.mimsave(mp4, frames, fps=FPS, macro_block_size=8, quality=7)
    small = [np.asarray(Image.fromarray(f).resize((480, 220), Image.LANCZOS)) for f in frames[::6]]
    gif = MEDIA / f"{TAG}.gif"
    imageio.mimsave(gif, small, duration=0.3, loop=0)
    for k, f in keys.items():
        Image.fromarray(f).save(MEDIA / f"{TAG}_key_{k}.png", optimize=True)
    print(f"MP4 {mp4.stat().st_size / 1e6:.2f} MB, {len(frames) / FPS:.1f} s；GIF {gif.stat().st_size / 1e6:.2f} MB")
    return {"mp4_s": len(frames) / FPS, "mp4_mb": mp4.stat().st_size / 1e6, "gif_mb": gif.stat().st_size / 1e6,
            "frames": len(frames)}


# ---------------------------------------------------------------- 圖
def plot_curves():
    d = json.loads((RUNS / "ex1_json.json").read_text(encoding="utf-8"))
    ph = d["physics"]
    log = {k: np.array(v) for k, v in ph["log"].items()}
    t = log["t"] - log["t"][0]
    t0 = log["t"][0]
    fig, ax = plt.subplots(4, 1, figsize=(10, 9.5), sharex=True)
    lab = [f"J{i + 1}" for i in range(6)]
    for i in range(6):
        ax[0].plot(t, np.degrees(log["q"][:, i]), label=lab[i])
        ax[1].plot(t, np.degrees(log["qd"][:, i]))
        ax[2].plot(t, log["tau"][:, i])
        ax[3].plot(t, 1e3 * (log["q_cmd"][:, i] - log["q"][:, i]))
    ax[0].set_ylabel("關節角 [deg]")
    ax[1].set_ylabel("關節速度 [deg/s]")
    ax[2].set_ylabel("力矩 [N·m]")
    ax[3].set_ylabel("命令 − 實際 [mrad]")
    ax[0].legend(ncol=6, fontsize=8, loc="upper right")
    for r in ph["results"]:
        if r["status"] != "ok":
            continue
        for a in ax:
            a.axvline(r["t_start"] - t0, color="0.75", lw=0.6)
        ax[0].text(r["t_start"] - t0 + 0.03, ax[0].get_ylim()[1], r.get("id") or r["cmd"], fontsize=7, va="top",
                   rotation=90, color="0.35")
    ax[3].set_xlabel("時間 [s]（灰線＝指令開始）")
    fig.suptitle(f"範例 1：JSON 指令程式物理執行（週期 {ph['cycle_s']:.2f} s、放置誤差 XY {ph['place_xy_err_mm']:.2f} mm）")
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_ex1_curves.png", dpi=110)
    plt.close(fig)


def plot_timeline(M):
    col = {"load": "#1971c2", "unload": "#4dabf7", "sort": "#f08c00", "refill": "#e03131", "wait": "#ced4da"}
    runs = [("ex2_order", "「把紅色物件放到料箱 A，然後幫 CNC 上料 3 件」seed 1"),
            ("ex2_parallel", "「Sort all objects while machining 2 parts」seed 3")]
    runs = [(k, t) for k, t in runs if M["runs"].get(k, {}).get("result")]
    fig, ax = plt.subplots(len(runs), 1, figsize=(11, 1.9 * len(runs) + 0.6), squeeze=False)
    for a, (k, title) in zip(ax[:, 0], runs, strict=True):
        res = M["runs"][k]["result"]
        for s in res["skills"]:
            y = 0 if s["action"] == "wait" else 1
            a.barh(y, s["t1"] - s["t0"], left=s["t0"], color=col.get(s["action"], "#888"), edgecolor="white")
            if s["action"] != "wait" and s["t1"] - s["t0"] > 4:
                a.text((s["t0"] + s["t1"]) / 2, y, s["action"], ha="center", va="center", fontsize=7, color="white")
        a.set_yticks([0, 1], ["等待", "技能"])
        a.set_title(f"{title}：{res['outcome']}、完工 {res['makespan']:.1f} s、加工 {res['n_cycles']} 件", fontsize=10)
        a.set_xlim(0, max(M["runs"][k2]["result"]["makespan"] for k2, _ in runs) * 1.02)
    ax[-1, 0].set_xlabel("模擬時間 [s]")
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in col.values()]
    fig.legend(hs, list(col), ncol=5, loc="lower right", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(MEDIA / f"{TAG}_ex2_timeline.png", dpi=110)
    plt.close(fig)


def plot_rl(M):
    rows = []
    for k, lab in (("ex3_n50", "種子 1000–1049"), ("ex3_n200", "種子 1000–1199")):
        res = M["runs"].get(k, {}).get("result")
        if res:
            rows.append((lab, res))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    x = np.arange(len(rows))
    for j, (key, c, nm) in enumerate((("rl", "#1971c2", "RL（SAC＋示範）"), ("scripted", "#f08c00", "腳本 FSM"))):
        p = np.array([r[key]["success_rate"] for _, r in rows]) * 100
        lo = np.array([r[key]["wilson95"][0] for _, r in rows]) * 100
        hi = np.array([r[key]["wilson95"][1] for _, r in rows]) * 100
        ax[0].bar(x + (j - 0.5) * 0.36, p, 0.36, color=c, label=nm, yerr=[p - lo, hi - p], capsize=4)
        ax[1].bar(x + (j - 0.5) * 0.36, [r[key]["err_succ_mean_mm"] for _, r in rows], 0.36, color=c)
        ax[2].bar(x + (j - 0.5) * 0.36, [r[key]["t_success_mean_s"] for _, r in rows], 0.36, color=c)
    for a, yl in zip(ax, ("成功率 [%]（Wilson 95 %）", "成功者平均放置誤差 [mm]", "平均首次成功時間 [s]"), strict=True):
        a.set_xticks(x, [lab for lab, _ in rows])
        a.set_ylabel(yl)
    ax[0].set_ylim(50, 102)
    ax[0].legend(fontsize=8, loc="lower left")
    ck = rows[-1][1].get("check_report", {})
    if ck:
        fig.suptitle(f"範例 3：取放 RL vs 腳本（與 T204 報告逐回合比對：RL {ck['rl']['same_success']}/{ck['rl']['compared']}、"
                     f"腳本 {ck['scripted']['same_success']}/{ck['scripted']['compared']} 成敗相同）", fontsize=11)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_ex3_results.png", dpi=110)
    plt.close(fig)


def plot_manual(M):
    m = M["manual"]
    items = [("可執行片段（輸出逐行比對）", m["check_snippets"]), ("範例輸出區塊（逐行比對）", m["output_blocks"]),
             ("repo 路徑（存在）", m["repo_paths"]), ("連結（存在／錨點）", m["links"]),
             ("腳本指令（存在）", m["script_commands"]), ("指令選項（在原始碼中）", m["flags"]),
             ("Gymnasium 環境 ID（已註冊）", m["gym_ids"]), ("錯誤碼（與程式一致）", m["error_codes"])]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.barh(range(len(items)), [v for _, v in items], color="#2f9e44")
    for i, (_, v) in enumerate(items):
        ax.text(v + 0.5, i, str(v), va="center", fontsize=9)
    ax.set_yticks(range(len(items)), [k for k, _ in items])
    ax.invert_yaxis()
    ax.set_xlabel("項數")
    ax.set_title(f"docs/MANUAL.md：{m['lines']} 行、{m['h2']} 章 {m['h3']} 節、{m['tables']} 個表；tests/test_manual.py 自動驗證的項目",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA / f"{TAG}_manual.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots", action="store_true", help="只重畫圖")
    ap.add_argument("--videos", action="store_true", help="只執行範例產生原始影片（可與 t403_report.py 同時跑）")
    a = ap.parse_args()
    if a.videos:
        run_examples()
        return
    if not a.plots:
        if not (RUNS / "ex3_video.mp4").exists():
            run_examples()
        media = compose()
        M = json.loads(DATA.read_text(encoding="utf-8"))
        M["media"] = media
        DATA.write_text(json.dumps(M, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    M = json.loads(DATA.read_text(encoding="utf-8"))
    plot_curves()
    plot_timeline(M)
    plot_rl(M)
    plot_manual(M)


if __name__ == "__main__":
    main()
