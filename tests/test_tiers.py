"""T401 測試分層的自我檢查：分層規則、-m 選取與 conftest 標記一致、非 model 層不得讀模型檔。"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import _MODEL_READS, _WATCH, MODELS_DIR, TIERS, _audit, tier_of

ROOT = Path(__file__).resolve().parents[1]


def test_tier_rule():
    assert tier_of([]) == "fast"
    assert tier_of(["parametrize", "fast"]) == "fast"
    assert tier_of(["slow", "skipif"]) == "slow"
    assert tier_of(["model"]) == "model" and tier_of(["model", "slow"]) == "model"
    for bad in (["fast", "slow"], ["fast", "model"]):
        with pytest.raises(ValueError):
            tier_of(bad)


def test_markers_registered_and_strict(pytestconfig):
    lines = pytestconfig.getini("markers")
    assert {ln.split(":")[0] for ln in lines} >= set(TIERS)
    assert pytestconfig.option.strict_markers


def test_audit_hook_records_only_model_zips(tmp_path):
    _WATCH["on"], saved = True, list(_MODEL_READS)
    try:
        _MODEL_READS.clear()
        _audit("open", (str(MODELS_DIR / "x_best.zip"), "rb", 0))
        _audit("open", (os.fsencode(MODELS_DIR / "y_best.zip"), "rb", 0))
        _audit("open", (str(MODELS_DIR / "x_log.json"), "r", 0))  # 訓練紀錄（文字）不算
        _audit("open", (str(tmp_path / "x_best.zip"), "rb", 0))  # 暫存模型（訓練煙霧測試）不算
        _audit("open", (7, "rb", 0))  # 檔案描述子
        _audit("exec", (object(),))
        assert _MODEL_READS == ["x_best.zip", "y_best.zip"]
        with open(tmp_path / "z.zip", "wb") as f:  # 真正的 open 事件經過 hook、不在 models/ 不記錄
            f.write(b"")
        assert _MODEL_READS == ["x_best.zip", "y_best.zip"]
    finally:
        _MODEL_READS[:] = saved


def test_collection_partition_and_selection(tmp_path):
    """子行程 --collect-only：每個測試恰屬一層、-m fast 選到的正好是 fast 層（含自動加標記者），
    讀取已訓練模型的測試（名稱含 trained／saved_models／same_seed／from_standard）都在 model 層。"""
    dump = tmp_path / "tiers.json"
    env = dict(os.environ, SIXAXIS_TIER_DUMP=str(dump))
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                          "-m", "fast"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    tiers = json.loads(dump.read_text())
    assert set(tiers.values()) <= set(TIERS) and len(tiers) > 600
    selected = {ln.strip() for ln in out.stdout.splitlines() if "::" in ln}
    assert selected == {k for k, t in tiers.items() if t == "fast"}
    keys = ("trained", "saved_models", "same_seed", "from_standard")
    model_like = {k for k in tiers if any(s in k.split("::")[-1] for s in keys)}
    assert model_like and all(tiers[k] == "model" for k in model_like)
    assert {t for t in tiers.values()} == set(TIERS)
