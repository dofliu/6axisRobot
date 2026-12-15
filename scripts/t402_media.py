"""T402 文件網站的媒體與量測：本機 HTTP 伺服器提供 docs/ → Playwright（Node）量測與擷取 →
導覽 MP4/GIF、截圖 PNG（256 色量化）、總覽圖、量測 JSON。

用法（repo 根目錄；需要 Node 版 Playwright 與 Chromium，雲端容器已預裝）：
    PYTHONPATH=. python3 scripts/t402_media.py [--date 2026-12-15]
輸出：docs/media/<日期>_T402{.mp4,.gif,_desktop.png,_phone.png,_dark.png,_overview.png}、
      docs/test-reports/data/<日期>_T402_capture.json（瀏覽器量測）
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import subprocess
import tempfile
import threading
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image

from sixaxis import docsite

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = docsite.ROOT
DOCS = ROOT / "docs"
FPS = 15


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve(directory: Path):
    h = functools.partial(_Quiet, directory=str(directory))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def quantize_png(path: Path, colors: int = 256) -> tuple[int, int]:
    """截圖轉 256 色調色盤 PNG（文字/平面色塊幾乎無損，檔案約 1/3）。回傳 (前, 後) 位元組。"""
    before = path.stat().st_size
    im = Image.open(path).convert("RGB")
    im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)
    return before, path.stat().st_size


def assemble(frames_dir: Path, mp4: Path, gif: Path) -> dict:
    manifest = json.loads((frames_dir / "manifest.json").read_text())
    seq = [(frames_dir / f, hold) for f, hold in manifest]
    w = imageio.get_writer(mp4, fps=FPS, codec="libx264", quality=None, macro_block_size=8,
                           ffmpeg_params=["-crf", "27", "-preset", "slow"])
    n = 0
    for f, hold in seq:
        im = imageio.imread(f)
        for _ in range(hold):
            w.append_data(im)
            n += 1
    w.close()
    # GIF 預覽（≤ 4 MB）：560 寬、每 4 個影片影格取 1（3.75 fps）、96 色
    gframes, k = [], 0
    for f, hold in seq:
        for _ in range(hold):
            if k % 4 == 0:
                im = Image.open(f).convert("RGB")
                im = im.resize((560, round(im.height * 560 / im.width)), Image.LANCZOS)
                gframes.append(im.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
            k += 1
    gframes[0].save(gif, save_all=True, append_images=gframes[1:], duration=267, loop=0, optimize=True)
    return {"video_frames": n, "video_seconds": n / FPS, "gif_frames": len(gframes),
            "mp4_bytes": mp4.stat().st_size, "gif_bytes": gif.stat().st_size}


def overview(model: dict, out: Path) -> None:
    """(a) 自動測試通過數 vs 日期（測試報告索引）；(b) 各階段完成項目與關鍵指標數。"""
    from datetime import date

    passed = model["passed"]
    d0 = date.fromisoformat(passed[0][0])
    phase_of = {c.task.id: c.task.phase for c in model["cards"]}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    colors = ["#2a6fdb", "#e07b28", "#2f9e5b", "#9b51c9", "#c43d5a"]
    for ph in range(1, 6):
        pts = [((date.fromisoformat(d) - d0).days, v) for d, v, tid in passed if phase_of.get(tid) == ph]
        if pts:
            x, y = zip(*pts)
            ax[0].scatter(x, y, s=22, color=colors[ph - 1], label=f"Phase {ph}", zorder=3)
    xs = [(date.fromisoformat(d) - d0).days for d, _, _ in passed]
    ax[0].plot(xs, [v for _, v, _ in passed], color="#888", lw=1, zorder=2)
    ax[0].set_xlabel(f"days since {passed[0][0]}")
    ax[0].set_ylabel("tests passed at report commit")
    ax[0].set_title("(a) automated tests per report (INDEX.md)")
    ax[0].grid(alpha=0.3)
    ax[0].legend(frameon=False, fontsize=9)
    names = [f"P{n}" for n, _ in model["phases"]]
    done = [sum(c.task.phase == n and c.task.status == "done" for c in model["cards"]) for n, _ in model["phases"]]
    total = [sum(c.task.phase == n for c in model["cards"]) for n, _ in model["phases"]]
    mets = [sum(len(c.entry.get("metrics", [])) for c in model["cards"] if c.task.phase == n) for n, _ in model["phases"]]
    x = np.arange(len(names))
    ax[1].bar(x - 0.2, total, 0.4, color="#cfd6de", label="roadmap items")
    ax[1].bar(x - 0.2, done, 0.4, color="#2a6fdb", label="done")
    ax[1].bar(x + 0.2, mets, 0.4, color="#e07b28", label="key metrics (traced)")
    for i in range(len(names)):
        ax[1].text(x[i] - 0.2, total[i] + 0.6, f"{done[i]}/{total[i]}", ha="center", fontsize=8)
        ax[1].text(x[i] + 0.2, mets[i] + 0.6, str(mets[i]), ha="center", fontsize=8)
    ax[1].set_xticks(x, names)
    ax[1].set_title("(b) items and traced metrics per phase")
    ax[1].legend(frameon=False, fontsize=9)
    ax[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-12-15")
    a = ap.parse_args(argv)
    stem = f"{a.date}_T402"
    media = DOCS / "media"
    prefix = media / stem
    srv, base = serve(DOCS)
    with tempfile.TemporaryDirectory() as td:
        frames = Path(td) / "frames"
        cap = DOCS / "test-reports" / "data" / f"{stem}_capture.json"
        subprocess.run(["node", str(ROOT / "scripts" / "t402_capture.js"), base, str(frames), str(prefix), str(cap)],
                       check=True)
        srv.shutdown()
        res = json.loads(cap.read_text())
        res["png"] = {}
        for k in ("desktop", "phone", "dark"):
            p = Path(f"{prefix}_{k}.png")
            b0, b1 = quantize_png(p)
            with Image.open(p) as im:
                res["png"][k] = {"bytes_raw": b0, "bytes": b1, "size": list(im.size)}
        res["video"] = assemble(frames, Path(f"{prefix}.mp4"), Path(f"{prefix}.gif"))
    model = docsite.collect(ROOT, strict=False)
    overview(model, Path(f"{prefix}_overview.png"))
    res["overview_bytes"] = Path(f"{prefix}_overview.png").stat().st_size
    cap.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("desktop_initial", "desktop_full", "phone", "video", "errors")},
                     ensure_ascii=False))
    print("search:", {k: len(v) for k, v in res["search"].items()}, "dialog:", res["dialog"])
    bad = [k for k in ("errors", "imgs_broken") if res[k]] + (["hscroll"] if res["phone"]["scrollWidth"] >
                                                             res["phone"]["inner"] else [])
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
