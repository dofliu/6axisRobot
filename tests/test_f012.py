"""F012：SortCell 的鬆爪接觸修正（F003）與工作站控制器的馬達力矩夾限。"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pybullet")

from sixaxis import drivetrain as DT  # noqa: E402
from sixaxis import speedaudit as A  # noqa: E402
from sixaxis.contactfix import ReleaseProbe  # noqa: E402
from sixaxis.graspsim import GraspScene  # noqa: E402


def _pick(seq=True, probe=False, **kw):
    """夾 → 抬 → 轉 J6 120° → 張開；回傳逐步關節角、物件位置與（可選）鬆爪普查。"""
    with tempfile.TemporaryDirectory() as td:
        s = GraspScene(urdf_path=Path(td) / "a.urdf", **kw)
        pr = ReleaseProbe(s.g, clock=lambda: s.t) if probe else None
        s.g.close(40.0)
        s.wait(0.2)
        q = s.lift_pose(0.05)
        s.move_to(q, 0.5)
        q = q.copy()
        q[5] += np.radians(120.0)
        s.move_to(q, 1.2)
        s.g.open()
        s.wait(0.05)
        if pr:
            pr.settle()
        out = np.array(s.rec["q"]), np.array(s.rec["obj"]), pr.detach() if pr else None
        s.close()
    return out


def test_release_probe_is_read_only():
    """鬆爪普查不改變模擬；記到的持物淨轉角＝J6 轉角，且只有張開指令時指墊上有接觸才記一筆。"""
    a, b = _pick(), _pick(probe=True)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    (r,) = b[2]
    assert abs(abs(r["dpsi"]) - 120.0) < 0.5 and r["n_pts"] > 0
    assert r["moved_mm"] == pytest.approx(np.hypot(r["dxy_mm"], r["dz_mm"]))


def test_clip_is_bitwise_neutral_below_the_limit():
    """需求沒有超過額定時，夾限與不夾限逐位元相同（有、無轉子慣量）。"""
    for kw in ({}, {"rotor": 1.0, "finger_vmax": 0.15}):
        a, b = _pick(**kw), _pick(tau_clip=1.0, **kw)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("clip", [None, 1.0, 0.5])
def test_clip_limits_applied_torque_and_keeps_demand(clip):
    """設定點突然後退：施加的馬達力矩不超過 clip × 額定；量測器記的仍是夾限前的需求（> 額定）。"""
    with tempfile.TemporaryDirectory() as td:
        s = GraspScene(urdf_path=Path(td) / "a.urdf", rotor=1.0, tau_clip=clip)
        used, apply = [], s.sim.apply_torques
        s.sim.apply_torques = lambda tau: (used.append(np.abs(tau) / s.r.tau_max), apply(tau))[1]
        m = A.CellSpeedMeter(s)
        s._hold(s.q_grasp + np.array([0.0, 0.05, 0.0, 0.0, 0.0, 0.0]))
        s.wait(0.3)
        need, e = m.detach(), np.abs(s.sim.get_state()[0] - s._q_cmd).max()
        s.close()
    assert need["tau_max"] > 1.5 and need["tau_events"][0]["joint"] == 2
    if clip is None:
        assert np.max(used) == pytest.approx(need["tau_max"], abs=1e-3)
    else:
        assert np.max(used) <= clip + 1e-12 and np.max(used) == pytest.approx(clip)
    assert e < 1e-4  # 夾限後仍到達設定點


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_bad_clip_is_rejected(bad):
    with tempfile.TemporaryDirectory() as td, pytest.raises(ValueError):
        GraspScene(urdf_path=Path(td) / "a.urdf", tau_clip=bad)


def test_stop_1dof_matches_closed_form():
    """不夾限時的連續解：ahead 行程 v0/ω_n、需求 J ω_n v0；目前姿態行程 v0/(e ω_n)、需求 2 J ω_n v0。
    飽和時減速度＝τ_lim/J，行程不短於 v0²/(2a)（全程最大減速的下界）。"""
    v0, J, wn = 1.5, 2.8, 60.0
    a = DT.stop_1dof(v0, J, wn=wn, dt=1e-5)
    b = DT.stop_1dof(v0, J, wn=wn, ahead=False, dt=1e-5)
    assert a["travel"] == pytest.approx(v0 / wn, rel=2e-3) and a["need"] == pytest.approx(J * wn * v0)
    assert b["travel"] == pytest.approx(v0 / wn / np.e, rel=2e-3)
    assert b["need"] == pytest.approx(2 * J * wn * v0)
    assert a["sat_ms"] == b["sat_ms"] == 0.0
    c = DT.stop_1dof(v0, J, tau_lim=100.0, wn=wn, ahead=False, dt=1e-5)
    assert c["sat_ms"] > 10.0 and c["travel"] > 3 * b["travel"]
    assert v0**2 / (2 * 100.0 / J) * (1 - 1e-3) <= c["travel"] < v0 / wn * 1.5
    assert abs(c["end"]) < 1e-5  # 仍回到設定點


@pytest.mark.parametrize("stop", ["ahead", "here"])
def test_stop_trial_matches_1dof_model(stop):
    """搬運中只轉關節 1、力矩飽和的停止：PyBullet 的行程與單軸模型一致（相對差 < 1 %）。"""
    v = float(np.radians(90.0))
    r = DT.stop_trial("swing", v, stop, rotor=1.0, tau_clip=1.0)
    m = DT.stop_1dof(v, r["J1"], 150.0, ahead=stop == "ahead")
    assert r["need"] > 1.5 and r["over_ms"] > 10.0
    assert r["travel"] == pytest.approx(m["travel"], rel=0.01)
    assert r["need"] * 150.0 == pytest.approx(m["need"], rel=0.02)
    assert r["over_ms"] == pytest.approx(m["sat_ms"], abs=1.0)


def test_f012_options_reach_workstations():
    """預設：SortCell 開啟鬆爪修正、不夾限；tau_clip 由四個設定類別傳到場景。"""
    from sixaxis.shift import ShiftCell, ShiftConfig
    from sixaxis.sorting import SortCell, SortConfig
    from sixaxis.taskcell import CellConfig, TaskCell
    from sixaxis.tending import TendConfig

    assert SortConfig().release_fix
    assert all(c().tau_clip is None for c in (SortConfig, TendConfig, CellConfig, ShiftConfig))
    for make in (lambda: SortCell([], SortConfig(tau_clip=0.8)),
                 lambda: TaskCell(ccfg=CellConfig(tau_clip=0.8)),
                 lambda: ShiftCell(scfg=ShiftConfig(T_shift=60.0, tau_clip=0.8))):
        c = make()
        try:
            assert np.array_equal(c.s.tau_lim, 0.8 * c.s.r.tau_max) and c.s.g.release_fix is not None
        finally:
            c.close()
    c = SortCell([], SortConfig(release_fix=False))
    assert c.s.g.release_fix is None and c.s.tau_lim is None
    c.close()


@pytest.mark.slow
def test_sort_cell_release_fix_keeps_object_in_place():
    """SortCell 單件迴歸：藍柱（yaw −100°）持物淨轉約 170° 後在料箱 A 鬆爪。
    沒有修正時，過期的反向接觸點把物件帶走約 9 mm；修正清除一次後物件留在原位。"""
    from sixaxis.sorting import CLASSES, Part, SortCell, SortConfig

    out = {}
    for fix in (False, True):
        c = SortCell([Part(CLASSES["blue"], (0.50, 0.02), np.radians(-100.0))], SortConfig(release_fix=fix))
        pr = ReleaseProbe(c.s.g)
        r = c.run()
        pr.settle()
        out[fix] = r, pr.detach()
        c.close()
    (off, (a,)), (on, (b,)) = out[False], out[True]
    assert abs(a["dpsi"]) > 150.0 and a["n_stale"] > 0 and a["max_angle"] > 150.0
    assert a["moved_mm"] > 5.0 and off["release_purges"] == []
    assert b["n_stale"] == a["n_stale"] and len(on["release_purges"]) == 1  # 鬆爪前兩者完全相同
    assert b["moved_mm"] < 0.5 and on["success"] and on["n_correct"] == 1
