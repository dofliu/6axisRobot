"""更新／檢查 docs/realrobot/PROTOCOL.md 的自動段落（樣本數、預期值、來源）。需 PYTHONPATH=.
用法：python3 scripts/t609_protocol.py [--check]"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from sixaxis import realrobot as R
from sixaxis.realtwin import EXPECTED

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "realrobot" / "PROTOCOL.md"
#: 每次試驗的估計分鐘數（規劃用，未實測）與內容
GROUPS = {
    "E2": (1.0, "多正弦，2 個關節各 5 次"), "E1U": (0.2, "靜止讀值"), "E1R": (0.25, "5 個位姿 × 30 循環"),
    "E1A": (1.0, "20 個位姿 × 3 次"), "E5": (0.5, "8 段移動 × 3 種速度 × 2 次"), "E5G": (0.5, "夾持＋釋放計時"),
    "E3M": (1.5, "斜面摩擦"), "E3C": (1.0, "5 個力 × 3 次"), "E3F": (1.5, "8 個比例 × 5 次"),
    "E4": (1.5, "4 個放置點 × 10 次"), "E6Y": (1.0, "兩側各 7 個偏移 × 5 次"), "E6D": (1.0, "7 個延遲 × 10 次（選做）"),
}  # fmt: skip


def samples() -> str:
    c = Counter(p["exp"] for p in R.make_plan(R.Setup()))
    L = ["| 組別 | 內容 | 次數 | 每次（估計） | 小計 |", "|---|---|---|---|---|"]
    tot = 0.0
    for k, (m, txt) in GROUPS.items():
        tot += m * c[k]
        L.append(f"| {k} | {txt} | {c[k]} | {m:g} 分 | {m * c[k]:.0f} 分 |")
    L.append(f"| **合計** | | **{sum(c.values())}** | | **{tot / 60:.1f} 小時**（不含架設、暖機與校正） |")
    return "\n".join(L)


def _num(v) -> str:
    return "—" if v is None else f"{v:g}"


def expected() -> str:
    L = ["| 指標 | 模擬預期 | 容許帶 | 容許帶的理由 | 預期值來源 |", "|---|---|---|---|---|"]
    for k, m in json.loads(EXPECTED.read_text(encoding="utf-8"))["metrics"].items():
        if k == "rp_mm":
            v, b = "規格 UR5 0.1、UR5e 0.03", "0 到規格值"
        elif k == "jaw_half_mm":
            v, b = "(開口 − 工件寬)/2", "±1"
        else:
            lo, hi = m["band"]
            v, b = _num(m["value"]), f"≥ {lo:g}" if hi is None else f"{lo:g} 到 {hi:g}"
        s = m["source"]
        if s == "sim":
            src = "[T609](../test-reports/2027-01-01_T609.md)"
        elif s.startswith("sources.json"):
            src = "附錄 A"
        else:
            p = s.replace("../../", "../")
            src = f"[{re.search(r'_(T[0-9a-z]+)', p).group(1)}]({p})"
        L.append(f"| {m['label']} | {v} | {b} | {m['why']} | {src} |")
    return "\n".join(L)


def sources() -> str:
    d = json.loads((ROOT / "docs/realrobot/data/sources.json").read_text(encoding="utf-8"))["sources"]
    L = [
        "引文為原文逐字（忽略空白），由下載的原始檔比對；查證日期 2027-01-01。",
        "",
        "| 用途 | 來源 | 引文 |",
        "|---|---|---|",
    ]
    for s in d:
        quote = " ".join(s["quote"].split())
        L.append(f"| {s['use']} | [{s['title']}]({s['url']}) | {quote} |")
    return "\n".join(L)


def render(text: str) -> str:
    for name, fn in (("samples", samples), ("expected", expected), ("sources", sources)):
        pat = re.compile(rf"<!-- auto:{name} -->.*?<!-- /auto -->", re.S)
        if len(pat.findall(text)) != 1:
            raise ValueError(f"自動段落 {name} 應剛好一個")
        text = pat.sub(lambda _, f=fn, n=name: f"<!-- auto:{n} -->\n{f()}\n<!-- /auto -->", text)
    return text


if __name__ == "__main__":
    old = DOC.read_text(encoding="utf-8")
    new = render(old)
    if "--check" in sys.argv:
        sys.exit("PROTOCOL.md 的自動段落不是最新" if new != old else 0)
    DOC.write_text(new, encoding="utf-8")
