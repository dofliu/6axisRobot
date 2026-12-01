"""scripts/t206b_compare.py：各輪比較的階段率與重疊計數（合成資料，可手算）。"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import t206b_compare as cmp  # noqa: E402


def _rec(seed, success=False, grasp=False, collision=False, drop=False):
    return {"seed": seed, "success": success, "collision": collision, "obstacle_hit": collision, "drop": drop,
            "t_grasp": 1.0 if grasp else None, "t_lift": 1.5 if grasp else None,
            "t_place": 2.0 if success else None}


def test_compare_rates_and_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(cmp, "DATA", tmp_path)
    # A：兩個種子，各 4 回合；B：兩個種子
    A = {"results": {"m_s0": [_rec(0, True, True), _rec(1), _rec(2, collision=True), _rec(3)],
                     "m_s1": [_rec(0), _rec(1, True, True), _rec(2), _rec(3)],
                     "via": [_rec(0, True, True)] * 4,
                     "m_s0@0": [_rec(0, True, True)] * 4, "via@1": [_rec(0)] * 4}}  # 課程階段分佈不計入
    B = {"results": {"n_s0": [_rec(0, True, True), _rec(1, True, True), _rec(2, grasp=True), _rec(3)],
                     "n_s1": [_rec(0, True, True), _rec(1, True, True), _rec(2, True, True), _rec(3)]}}
    (tmp_path / "a.json").write_text(json.dumps(A))
    (tmp_path / "b.json").write_text(json.dumps(B))
    r = cmp.compare("a", "b")
    assert r["models_a"] == ["m_s0", "m_s1"]  # via 不計入 RL
    assert r["stages"]["success"]["a_seeds"] == [0.25, 0.25]
    assert r["stages"]["success"]["b_seeds"] == [0.5, 0.75]
    assert r["stages"]["grasp"]["b_seeds"] == [0.75, 0.75]
    assert r["stages"]["timeout"]["a_seeds"] == [0.5, 0.75]
    assert r["stages"]["success"]["welch"]["diff"] == pytest.approx(0.375)
    assert r["overlap"] == {"union_a": 2, "union_b": 3, "both": 2}
