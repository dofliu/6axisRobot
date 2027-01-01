"""T403 使用手冊（docs/MANUAL.md）的可驗證性：

* `<!-- check -->` 標記的 Python 片段實際執行，輸出與手冊下一個 ```text 區塊逐行相同
  （numpy 2.4.6；其他版本只要求可執行）
* 手冊提到的 repo 檔案、相對連結、頁內錨點都存在
* `python3 scripts/…`、`python3 examples/…` 指令的腳本存在、用到的 `--選項` 在腳本原始碼中
* Gymnasium 環境 ID 已註冊、錯誤碼表與程式一致、`模組.名稱` 形式的 API 名稱存在、第 5 章製程表的入口函式存在
"""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "docs/MANUAL.md"
TEXT = MANUAL.read_text(encoding="utf-8")
REF_NUMPY = "2.4.6"  # 手冊輸出的產生版本


# ---------------------------------------------------------------- 解析
def fenced_blocks(text: str) -> list[dict]:
    """回傳所有圍欄區塊：{lang, code, start(行號), marker(前一個非空行若為 <!-- … -->)}。"""
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        m = re.match(r"^```(\w*)\s*$", lines[i])
        if m:
            j = i + 1
            while j < len(lines) and lines[j].strip() != "```":
                j += 1
            k = i - 1
            while k >= 0 and not lines[k].strip():
                k -= 1
            prev = lines[k].strip() if k >= 0 else ""
            marker = prev[4:-3].strip() if prev.startswith("<!--") and prev.endswith("-->") else None
            code = "\n".join(lines[i + 1:j])
            out.append({"lang": m.group(1), "code": code, "start": i + 1, "marker": marker})
            i = j + 1
        else:
            i += 1
    return out


BLOCKS = fenced_blocks(TEXT)


def checked_snippets(marker: str = "check") -> list[tuple[str, str]]:
    """(code, expected) 對：check（或 check-slow：含物理模擬）片段＋其後的 text 區塊。"""
    pairs = []
    for n, b in enumerate(BLOCKS):
        if b["marker"] == marker and b["lang"] == "python":
            nxt = BLOCKS[n + 1]
            assert nxt["lang"] == "text", f"第 {b['start']} 行的 check 片段後沒有輸出區塊"
            pairs.append((b["code"], nxt["code"]))
    return pairs


def slug(heading: str) -> str:
    """GitHub 標題錨點：小寫、移除非字母數字/空白/連字號/底線字元、空白換成連字號。"""
    s = heading.strip().lower()
    s = "".join(ch for ch in s if ch.isalnum() or ch in " -_")
    return s.replace(" ", "-")


def anchors(text: str) -> set[str]:
    out = set()
    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and (m := re.match(r"^#{1,6}\s+(.*)$", line)):
            out.add(slug(m.group(1)))
    return out


def prose(text: str) -> str:
    """去掉圍欄區塊的本文（行內反引號仍保留）。"""
    return re.sub(r"^```.*?^```\s*$", "", text, flags=re.S | re.M)


# ---------------------------------------------------------------- 片段執行
DRIVER = r"""
import contextlib, io, json, sys
codes = json.load(sys.stdin)
outs = []
for code in codes:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<manual>", "exec"), {"__name__": "__manual__"})
    outs.append(buf.getvalue())
sys.stdout.write(json.dumps(outs))
"""


def _run_snippets(pairs):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-c", DRIVER], input=json.dumps([c for c, _ in pairs]), text=True,
                       capture_output=True, cwd=ROOT, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    outs = json.loads(r.stdout[r.stdout.index("["):])
    if np.__version__ != REF_NUMPY:
        pytest.skip(f"numpy {np.__version__} ≠ {REF_NUMPY}：片段可執行，不逐行比對輸出")
    for (code, exp), got in zip(pairs, outs, strict=True):
        assert got.rstrip("\n").splitlines() == exp.splitlines(), f"片段輸出與手冊不符：\n{code}\n---\n{got}"


def test_checked_snippets_run_and_match_output():
    pairs = checked_snippets()
    assert len(pairs) >= 5, "手冊應至少有 5 個可驗證片段"
    _run_snippets(pairs)


@pytest.mark.slow
def test_checked_physics_snippets_run_and_match_output():
    pairs = checked_snippets("check-slow")
    assert len(pairs) >= 2
    _run_snippets(pairs)


def test_snippet_parser_pairs_code_with_output():
    pairs = checked_snippets() + checked_snippets("check-slow")
    assert all("print(" in c and e.strip() for c, e in pairs)


# ---------------------------------------------------------------- 檔案與連結
PATH_RE = re.compile(r"`((?:sixaxis|scripts|examples|tests|docs|models|data|robots)/[^`\s]*)`")


def test_repo_paths_exist():
    missing = []
    for p in sorted(set(PATH_RE.findall(TEXT))):
        if any(t in p for t in ("<", "*", "…", "T20x", "t30x")):
            continue  # 樣式／預留位置
        if not (ROOT / p.rstrip("/")).exists():
            missing.append(p)
    assert not missing, f"手冊提到但不存在的路徑：{missing}"
    assert len(set(PATH_RE.findall(TEXT))) >= 40


def test_relative_links_and_anchors():
    links = re.findall(r"\]\(([^)\s]+)\)", prose(TEXT))
    heads = anchors(TEXT)
    bad = []
    for ln in links:
        if ln.startswith(("http://", "https://")):
            continue
        path, _, frag = ln.partition("#")
        if path:
            if not (MANUAL.parent / path).resolve().exists():
                bad.append(ln)
        elif frag not in heads:
            bad.append(ln)
    assert not bad, f"失效的連結或錨點：{bad}"
    assert sum(ln.startswith("#") for ln in links) >= 15


def test_slug_rules():
    assert slug("4. 下達 JSON 指令（T007）") == "4-下達-json-指令t007"
    assert slug("6. 高階指令與主動判斷（T208、T304–T306）") == "6-高階指令與主動判斷t208t304t306"


# ---------------------------------------------------------------- 指令與選項
CMD_RE = re.compile(r"python3\s+((?:scripts|examples)/[\w./-]+\.py)([^\n#]*)")


def test_commands_reference_existing_scripts_and_flags():
    cmds = CMD_RE.findall(TEXT)
    assert len(cmds) >= 12
    bad = []
    for script, args in cmds:
        f = ROOT / script
        if not f.exists():
            bad.append(script)
            continue
        src = f.read_text(encoding="utf-8")
        for flag in re.findall(r"(--[\w-]+)", args):
            if flag not in src:
                bad.append(f"{script} {flag}")
    assert not bad, f"不存在的腳本或選項：{bad}"


def test_pip_and_pytest_commands():
    assert "--no-build-isolation pybullet==3.2.7" in TEXT
    for tier in ("fast", "slow", "model"):
        assert f"python3 -m pytest -m {tier}" in TEXT
    req = (ROOT / "requirements.txt").read_text()
    assert "numpy==2.4.6" in req and "2.4.6" in TEXT


# ---------------------------------------------------------------- 程式一致性
def test_gym_ids_registered():
    import gymnasium as gym

    for mod in ("rlenv", "rlpick", "rlplace", "rlrand", "rlobst", "perception", "rlhist"):
        importlib.import_module(f"sixaxis.{mod}")
    ids = set(re.findall(r"SixAxis\w+-v0", TEXT))
    assert len(ids) == 7
    assert ids <= set(gym.registry), ids - set(gym.registry)


def test_error_code_tables_match_code():
    src = "".join((ROOT / f"sixaxis/{m}.py").read_text(encoding="utf-8")
                  for m in ("commands", "orders", "ordercell"))
    codes = set(re.findall(r"^\| ([A-Z_]{5,}) \|", TEXT, flags=re.M))
    assert {"SYNTAX", "RANGE", "UNREACHABLE", "LIMIT", "COLLISION", "GRIP_EMPTY", "UNKNOWN_OBJECT",
            "INVALID_DEST", "MISSING", "AMBIGUOUS", "INSUFFICIENT", "CAPACITY", "CONFLICT",
            "BLOCKED"} <= codes
    assert all(f'"{c}"' in src for c in codes), [c for c in codes if f'"{c}"' not in src]


def _modules() -> set[str]:
    return {p.stem for p in (ROOT / "sixaxis").glob("*.py") if p.stem != "__init__"}


def test_module_dot_names_exist():
    mods = _modules()
    inline = " ".join(re.findall(r"`([^`]+)`", prose(TEXT)))
    refs = set(re.findall(r"(?<![\w.])(?:sixaxis\.)?([a-z_]+)\.([A-Za-z_]\w*)", inline))
    checked, bad = 0, []
    for mod, name in sorted(refs):
        if mod not in mods or name in ("py",):
            continue
        m = importlib.import_module(f"sixaxis.{mod}")
        checked += 1
        if not hasattr(m, name):
            bad.append(f"{mod}.{name}")
    assert not bad, f"不存在的 API：{bad}"
    assert checked >= 40


def test_process_table_entry_points_exist():
    rows = [ln for ln in TEXT.splitlines() if re.match(r"^\| T1\d\d ", ln)]
    assert len(rows) == 12
    bad = []
    for row in rows:
        cells = row.split("|")
        mods = re.findall(r"`sixaxis/(\w+)\.py`", cells[2])
        names = [re.sub(r"\(.*", "", n) for n in re.findall(r"`([^`]+)`", cells[3])]
        loaded = [importlib.import_module(f"sixaxis.{m}") for m in mods]
        bad += [f"{mods}:{n}" for n in names if not any(hasattr(m, n) for m in loaded)]
        assert (ROOT / re.search(r"`(scripts/\w+\.py)`", cells[4]).group(1)).exists()
    assert not bad, bad


def test_workcell_coordinates_match_scene():
    from sixaxis import scene as S
    from sixaxis.gripper import CUBE, F_MAX, S_MAX, T_TCP

    sec = TEXT[TEXT.index("### 12.2"):]
    assert f"| 工作台頂面 z | {S.BENCH_TOP:.2f} |" in sec
    for k, (x, y) in enumerate(S.pocket_centers()):
        assert f"格 {k} ({x:.3f}, {y:.3f})".replace("-", "−") in sec
    assert f"z = {S.BENCH_TOP + CUBE.size[2] / 2:.3f}" in sec
    assert f"z = {S.BENCH_TOP + CUBE.size[2] / 2 + S.TRAY_PLATE_T:.3f}" in sec
    assert f"({S.BELT_PICK_XY[0]}, {S.BELT_PICK_XY[1]:.2f})" in sec
    assert f"{T_TCP[2, 3]:.3f}" in sec and f"{F_MAX:.0f} N" in sec and f"{S_MAX * 1e3:.0f} mm" in sec


def test_examples_and_readme_linked():
    for ex in ("ex1_json_commands.py", "ex2_high_level_order.py", "ex3_rl_train_eval.py"):
        assert (ROOT / "examples" / ex).exists() and f"examples/{ex}" in TEXT
    assert "docs/MANUAL.md" in (ROOT / "README.md").read_text(encoding="utf-8")
    for tag in ("ex1", "ex2", "ex3"):
        assert any(b["marker"] == f"output:{tag}" for b in BLOCKS)
