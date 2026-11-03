"""Memory planner of the noisy engines (noisy_cheb_fast, noisy_cheb_turbo) against what they really hold. Always on,
CPU, ~15 s.

The planner sizes batches as rows x per-row bytes + fixed bytes (_plan_bytes). Here the peak of live torch storages
over a run must stay within that, on the path with the largest peak: jumps in windows longer than
_probe_window(PROBES_MAX), which _locate brackets with PROBES_MAX + 1 = 65 probes before a short pass (rydberg chain,
dephasing + relaxation; this is what ran out of memory at n = 24 on a 40 GB A100: block-sized norm temporaries and a
view keeping the probe block alive into the next pass, 134-148 vectors per row against 104 planned).
Tracker: a TorchDispatchMode records every storage of >= 1/8 vector that a non-view op allocates, and a finalizer
drops it. Views of numpy arrays are not allocations of the engine's own: the Bessel coefficient tables (K x probes
complex, independent of 2^n, built in numpy) are therefore not counted, and are not planned either."""
import dataclasses
import pathlib
import sys
import warnings
import weakref

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from emu_cheb.solvers import noisy_cheb as ref
from emu_cheb.solvers import noisy_cheb_fast as fast
from emu_cheb.solvers import noisy_cheb_turbo as turbo

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import stress_cases as sc  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore")
N, ROWS = 12, 4


def _case():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = sc.make_case("rydberg", "chain", N, "typical", "typical", "deph_relax", durations=sc.PULSER_DURATIONS)
        return sc.sequence_data(case), sc.fractions(case)


def _peak_bytes(run):
    """(result of run(), peak bytes of live storages of >= 2^n / 8 amplitudes allocated by torch ops during it)."""
    floor, live, peak, seen = 2 * 2 ** N, [0], [0], set()

    def gone(ptr, nbytes):
        live[0] -= nbytes
        seen.discard(ptr)

    class Track(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if not func.is_view:
                for t in tree_flatten(out)[0]:
                    if isinstance(t, torch.Tensor):
                        st = t.untyped_storage()
                        ptr = st.data_ptr()
                        if ptr and ptr not in seen and st.nbytes() >= floor:
                            seen.add(ptr)
                            live[0] += st.nbytes()
                            peak[0] = max(peak[0], live[0])
                            weakref.finalize(st, gone, ptr, st.nbytes())
            return out

    with Track():
        res = run()
    return res, peak[0]


@pytest.fixture(scope="module")
def runs():
    sd, fr = _case()
    shot = [dataclasses.replace(sd, omega=sd.omega * (1 + 1e-3 * i)) for i in range(ROWS)]  # per-row H~ in turbo
    out = {}
    for name, engine, sds in [("fast", fast, [sd] * ROWS), ("turbo", turbo, [sd] * ROWS),
                              ("turbo, per-row H", turbo, shot)]:
        res, peak = _peak_bytes(lambda: engine.run_sequence_data(sds, fr, seed=0, max_batch=ROWS))
        models = [ref._Model(sd, torch.device("cpu"))] * ROWS if sds[0] is sds[-1] else \
            [ref._Model(s, torch.device("cpu")) for s in sds]
        per_row, fixed = (fast._plan_bytes(models[0], len(fr), False) if engine is fast
                          else turbo._plan_bytes(models, len(fr), False))
        out[name] = res, peak, per_row, fixed
    return out


@pytest.mark.parametrize("name", ["fast", "turbo", "turbo, per-row H"])
def test_peak_within_plan(runs, name):
    res, peak, per_row, fixed = runs[name]
    vector = 16 * 2 ** N
    assert res.stats["batches"] == 1 and res.stats["jumps"] >= ROWS  # one batch of ROWS rows, jumps located
    print(f"{name}: peak {peak / vector / ROWS:.2f} vectors per row (with the fixed part), planned "
          f"{(ROWS * per_row + fixed) / vector / ROWS:.2f}")
    assert peak <= ROWS * per_row + fixed, (peak / vector, (ROWS * per_row + fixed) / vector)


def test_fast_and_turbo_agree(runs):
    """The memory fixes change no arithmetic: fast and turbo still give the same trajectories."""
    a, b = runs["fast"][0], runs["turbo"][0]
    assert a.stats["jumps"] == b.stats["jumps"]
    assert float((a.occupations - b.occupations).abs().max()) < 1e-8


@pytest.mark.parametrize("engine", [fast, turbo], ids=["fast", "turbo"])
def test_memory_error_up_front(engine, monkeypatch):
    """memory_bytes below one row's need: MemoryError before any batch runs; one row's need: one row per batch."""
    sd, fr = _case()
    model = ref._Model(sd, torch.device("cpu"))
    per_row, fixed = (fast._plan_bytes(model, len(fr), False) if engine is fast
                      else turbo._plan_bytes([model], len(fr), False))
    started = []
    monkeypatch.setattr(fast._Batch, "run", lambda self: started.append(1))
    with pytest.raises(MemoryError, match="single=True"):
        engine.run_sequence_data([sd] * 2, fr, memory_bytes=per_row + fixed - 1)
    assert not started
    monkeypatch.undo()
    res = engine.run_sequence_data([sd] * 2, fr, memory_bytes=per_row + fixed)
    assert res.stats["batches"] == 2
    assert np.isfinite(res.occupations.numpy()).all()
