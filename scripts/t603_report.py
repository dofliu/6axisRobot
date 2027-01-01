"""T603 估測時效與動作歷史（第一部分的基準評估與快取；設計與判準待基準量完後補上）。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f011b_report as F  # noqa: E402

from sixaxis import budget as B  # noqa: E402
from sixaxis import drivetrain as DT  # noqa: E402
from sixaxis import rlhist as H  # noqa: E402

DATA = F.DATA
CACHE = Path(os.environ.get("T603_CACHE", F.ROOT / "data" / "t603_runs"))
SNAP, CHUNK = CACHE / "snap", 25
START = {s: B.MODELS / "f008c" / f"rand_s{s}_ckpt.pt" for s in range(3)}
SETS = {"val": list(range(7000, 7200)), "test": F.C.SEEDS}


def load_policy(env, run: str, s: int, blank: str | None = None):
    """run＝start（既有策略直接移植，42 維）／scripted。"""
    import torch

    from sixaxis.rltrain import SB3Policy

    if run == "scripted":
        from sixaxis.rlrand import ScriptedRandPlacePolicy

        return env.hook.wrap_policy(ScriptedRandPlacePolicy(env)) if env.hook else ScriptedRandPlacePolicy(env)
    return start_policy(torch.load(START[s], weights_only=True)["actor"], SB3Policy)


def start_policy(actor, wrap):
    e = B.make_env("histplace", {"use_age": False, "k_act": 0, **DT.TRAIN_KW})
    model, _ = B._new_model("histplace", e, 0, {}, buffer_size=1)
    e.close()
    model.policy.actor.load_state_dict(actor)
    return H.HistPolicy(wrap(model), H.N_BASE)


def _file(st, cond, run, s, blank, i) -> Path:
    return CACHE / f"ev_{st}_{cond}_{run}_{s}_{blank or 'full'}_{i}.json"


def eval_job(a) -> str:
    st, cond, run, s, blank, i = a
    out = _file(*a)
    if not out.exists():
        import torch

        torch.set_num_threads(1)
        env = H.make_cond(cond, DT.TRAIN_KW)
        pol = load_policy(env, run, s, blank)
        rows = [H.run_hist_episode(env, pol, sd) for sd in SETS[st][i:i + CHUNK]]
        env.close()
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, default=float))
        tmp.rename(out)
    return str(out.name)


def rows_of(st, cond, run, s, blank=None) -> list[dict]:
    r = [x for i in range(0, 200, CHUNK) for x in json.loads(_file(st, cond, run, s, blank, i).read_text())]
    assert [x["seed"] for x in r] == SETS[st]
    return r


BASE = [("val", c, "start", s, None) for c in ("cam", "clean", "model0", "noocc", "gt", "model10") for s in range(3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.base:
        F.pool(eval_job, [(*g, i) for g in BASE for i in range(0, 200, CHUNK)], a.procs)
        for g in BASE:
            r = rows_of(*g)
            print(g, np.mean([x["success"] for x in r]))


if __name__ == "__main__":
    main()
