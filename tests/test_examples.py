"""T403 範例腳本（examples/）：實際執行並與 docs/MANUAL.md 的輸出區塊逐行比對（numpy 2.4.6；牆鐘時間遮蔽），
另檢查各範例宣稱的性質（放置誤差、錯誤碼、規劃拆解、終態＝預期、與 T204 報告逐回合一致）。"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MANUAL = (ROOT / "docs/MANUAL.md").read_text(encoding="utf-8")
REF_NUMPY = "2.4.6"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def manual_block(tag: str) -> list[str]:
    m = re.search(rf"<!-- output:{tag} -->\s*\n```text\n(.*?)\n```", MANUAL, flags=re.S)
    assert m, tag
    return m.group(1).splitlines()


def mask(line: str) -> str:
    """遮蔽牆鐘時間（與機器負載有關）：「牆鐘」之後 30 字內、緊接「 s」的數字。"""
    i = line.find("牆鐘")
    if i < 0:
        return line.rstrip()
    seg = re.sub(r"\d+(?:\.\d+)?(?= s)", "#", line[i:i + 30])
    return (line[:i] + seg + line[i + 30:]).rstrip()


def run_example(args: list[str], timeout: float = 900) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT, env=env,
                          timeout=timeout)


def assert_lines_in_order(expected: list[str], got: str):
    """手冊的每一行（遮蔽後）依序出現在實際輸出中。"""
    out = [mask(x) for x in got.splitlines()]
    k = 0
    for line in expected:
        e = mask(line)
        while k < len(out) and out[k] != e:
            k += 1
        assert k < len(out), f"手冊輸出行未出現在實際輸出：{line!r}\n實際輸出：\n{got}"
        k += 1


def test_mask_rules():
    assert mask("    結果：成功，週期 8.21 s（dry-run 預估 8.22 s），模擬牆鐘 1.8 s") == \
        "    結果：成功，週期 8.21 s（dry-run 預估 8.22 s），模擬牆鐘 # s"
    assert mask("    評估牆鐘：RL 25.8 s、腳本 26.1 s") == "    評估牆鐘：RL # s、腳本 # s"
    assert mask("（完工 115.0 s 模擬、牆鐘 49 s、加工循環 3）") == \
        "（完工 115.0 s 模擬、牆鐘 # s、加工循環 3）"


# ---------------------------------------------------------------- 範例 1
def test_ex1_programs_dry_run_and_error_cases():
    ex1 = _load("ex1_json_commands")
    from sixaxis.commands import Executor, parse

    for f in ("bench_to_tray.json", "bench_to_tray.dsl"):
        prog, setup = ex1.load_program(ROOT / "examples/programs" / f)
        cmds = parse(prog)
        dex = Executor()
        dex.q = ex1.start_q(setup)
        rep = dex.run(cmds)
        assert rep.ok and 6.0 < rep.t_total < 10.0, (f, rep.t_total)
        tg = ex1.release_targets(cmds)
        assert len(tg) == 1 and abs(tg[0][2] - 0.129) < 1e-9  # 料盤格放置高度
    rows = ex1.run_errors()
    assert len(rows) == 6 and all(r["ok"] for r in rows)
    assert {r["code"] for r in rows} == {"SYNTAX", "RANGE", "UNREACHABLE", "LIMIT"}


@pytest.mark.slow
def test_ex1_physics_matches_manual(tmp_path):
    out = tmp_path / "ex1.json"
    r = run_example(["examples/ex1_json_commands.py", "--json", str(out)])
    assert r.returncode == 0, r.stdout + r.stderr[-2000:]
    d = json.loads(out.read_text(encoding="utf-8"))
    ph = d["physics"]
    assert ph["ok"] and ph["place_xy_err_mm"] < 1.0 and abs(ph["place_z_err_mm"]) < 1.0
    assert ph["tilt_deg"] < 2.0
    assert abs(ph["cycle_s"] - d["dry_run"]["t_total"]) < 0.05  # 同起點：物理週期＝dry-run 預估
    grip = next(x for x in ph["results"] if x["cmd"] == "grip")
    assert abs(grip["fL_N"] - 40) < 1 and abs(grip["fR_N"] - 40) < 1
    log = ph["log"]
    assert len(log["t"]) > 700 and len(log["tau"][0]) == 6  # 10 ms 取樣 ≥ 7 s
    assert np.max(np.abs(np.array(log["tau"]))) < 150  # 未超過 J1–J3 額定
    if np.__version__ == REF_NUMPY:
        assert_lines_in_order(manual_block("ex1"), r.stdout)


@pytest.mark.slow
def test_ex1_dsl_program_physics():
    r = run_example(["examples/ex1_json_commands.py", "--program", "examples/programs/bench_to_tray.dsl",
                     "--no-errors"])
    assert r.returncode == 0, r.stdout + r.stderr[-2000:]
    m = re.search(r"放置誤差：XY ([\d.]+) mm", r.stdout)
    assert m and float(m.group(1)) < 1.0


# ---------------------------------------------------------------- 範例 2
def test_ex2_parse_only_rejects_out_of_grammar(capsys):
    ex2 = _load("ex2_high_level_order")
    assert ex2.main(["--parse-only"]) == 0
    out = capsys.readouterr().out
    for code in ("UNKNOWN_OBJECT", "INVALID_DEST", "MISSING", "SYNTAX"):
        assert code in out
    assert "put all the red cubes into bin A, then load 3 parts into the CNC" in out
    assert ex2.main(["--order", "把紫色物件放到料箱 A"]) == 2  # 語言層拒絕不建工作站


@pytest.mark.slow
def test_ex2_planning_rejection(tmp_path):
    out = tmp_path / "ex2r.json"
    r = run_example(["examples/ex2_high_level_order.py", "--order", "幫 CNC 上料 9 件", "--json", str(out)])
    assert r.returncode == 2, r.stdout + r.stderr[-2000:]
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["outcome"] == "rejected" and d["error"]["code"] == "INSUFFICIENT"


@pytest.mark.slow
def test_ex2_order_matches_manual(tmp_path):
    out = tmp_path / "ex2.json"
    r = run_example(["examples/ex2_high_level_order.py", "--json", str(out)])
    assert r.returncode == 0, r.stdout + r.stderr[-2000:]
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["outcome"] == "success" and d["goal_ok"] and d["decomp_ok"] and d["order_ok"]
    assert d["final"] == d["expected"] and d["n_cycles"] == 3 and not d["operator"]
    st = [s for s in d["skills"] if s["action"] != "wait"]
    assert [s["action"] for s in st] == ["sort", "load", "unload", "load", "unload", "load", "unload"]
    assert all(s["ok"] for s in st) and st[0]["stage"] == 0 and all(s["stage"] == 1 for s in st[1:])
    assert abs(d["makespan"] - 114.98) < 1.0  # T304 報告 §4 示範回合
    if np.__version__ == REF_NUMPY:
        assert_lines_in_order(manual_block("ex2"), r.stdout)


# ---------------------------------------------------------------- 範例 3
@pytest.mark.model
def test_ex3_eval_matches_manual_and_report(tmp_path):
    out = tmp_path / "ex3.json"
    r = run_example(["examples/ex3_rl_train_eval.py", "--n", "50", "--check-report", "--json", str(out)])
    d = json.loads(out.read_text(encoding="utf-8"))
    ck = d["check_report"]
    assert ck["scripted"]["same_success"] == 50 and d["scripted"]["success"] == 50
    assert d["paired"]["a_only"] + d["paired"]["b_only"] + d["paired"]["both"] + d["paired"]["neither"] == 50
    if np.__version__ == REF_NUMPY:
        assert r.returncode == 0, r.stdout + r.stderr[-2000:]
        assert ck["rl"]["same_success"] == 50 and ck["rl"]["max_abs_diff_e_xy_mm"] == 0.0
        assert_lines_in_order(manual_block("ex3"), r.stdout)
    else:  # 其他 numpy 版本：RL 回合少數成敗翻轉（CLAUDE.md），容許 ≤ 4
        assert ck["rl"]["same_success"] >= 46


@pytest.mark.model
def test_ex3_train_demo_runs(tmp_path):
    out = tmp_path / "ex3t.json"
    r = run_example(["examples/ex3_rl_train_eval.py", "--train-seconds", "12", "--n", "3",
                     "--out-dir", str(tmp_path / "m"), "--json", str(out)])
    assert r.returncode == 0, r.stdout + r.stderr[-2000:]
    tr = json.loads(out.read_text(encoding="utf-8"))["train_demo"]
    assert tr["timesteps"] > 0 and tr["curve"] and tr["curve"][0][0] <= 1
    assert (tmp_path / "m" / "demo_sac_ee_best.zip").exists()
    assert (tmp_path / "m" / "demo_sac_ee_log.json").exists()
    assert tr["committed"]["n"] == 3 and tr["planner"]["success"] == 3
    assert not (ROOT / "models" / "demo_sac_ee_best.zip").exists()  # 不動 models/
