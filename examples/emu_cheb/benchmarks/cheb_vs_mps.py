"""Wall time of emu_cheb's engines (quench, fast, turbo) against emu-mps, XY and Heisenberg chains, noiseless and with
FRESNEL's noise model. Writes a JSON of timings, then a figure from it.

Every code runs the very same pulser SequenceData samples (PulserData of one Rydberg-channel sequence, one sample per
trajectory), with the sequence's interaction replaced by a coupling stack [Jxx, Jyy, Jzz] (heisenberg_samples):
    XY:         Jxx = Jyy = J0 (a / r)^3, Jzz = 0
    Heisenberg: [Jxx, Jyy, Jzz] = (1.0, 0.7, 1.3) J0 (a / r)^3
(all pairs, chain of spacing a), constant drive Omega, delta for DURATION ns from the ground state. Noise: FRESNEL's
default model (dephasing, relaxation, SPAM; calibrated on the ground-Rydberg transition, a stand-in for these models;
pulser's own XY channel does not support relaxation, hence the coupling stack on the Rydberg channel for both).
emu-mps: MPSBackend._run_from_sequence_data per trajectory (the route of emu-mps' Heisenberg mode), dt = DT; with noise,
MPS_TRAJ trajectories are timed and the time is scaled to N_TRAJ (emu-mps' cost is linear in the trajectories). On CPU
with one thread (pasqal-dgx CPU node, XY n = 10: 11.5 s with 1 thread, 28 s with 8), in its own job (--codes cpu): on
a shared GPU node its threads competed with other jobs (82 s per noisy n = 4 trajectory instead of 2.4 s).
emu_cheb: emu_cheb.backend.run_sequence_data on all N_TRAJ samples at once ("quench" only noiseless); each engine runs
once untimed at every n first (Triton compiles one kernel per n). Noiseless results are cross-checked: max |<n_i>
difference| between emu-mps and each engine is stored.

Usage (repo root):  python examples/emu_cheb/benchmarks/cheb_vs_mps.py run out.json [--codes cpu|gpu|all] [--sizes ...]
                    python examples/emu_cheb/benchmarks/cheb_vs_mps.py plot cpu.json gpu.json --figure name  (-> .pdf/.png)
Results of the A100 run (jobs 1696963/1696964): examples/emu_cheb/benchmarks/cheb_vs_mps_data/.
FRESNEL's spec is read from FRESNEL_SPECS (default ~/.cache/pasqal/fresnel_specs.json).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
import warnings

import numpy as np

DT, DURATION, OMEGA, DELTA, SPACING, J0 = 10, 2000, 3.0, 1.0, 8.0, 1.0
FRACTIONS = [k / 10 for k in range(11)]
MODELS = {"XY": (1.0, 1.0, 0.0), "Heisenberg": (1.0, 0.7, 1.3)}
MPS_TRAJ = 5
MPS_BUDGET = 600.0  # s of measured run time: emu-mps stops growing n once one setting took longer than this
FRESNEL_SPECS = os.environ.get("FRESNEL_SPECS", os.path.expanduser("~/.cache/pasqal/fresnel_specs.json"))


def samples(n, anisotropy, noisy, n_traj):
    """(SequenceData samples with the coupling stack, MPSConfig, noise model)."""
    import pulser
    import torch
    from emu_base import PulserData
    from pulser.devices import MockDevice

    from emu_cheb.backend import heisenberg_samples

    seq = pulser.Sequence(pulser.Register.rectangle(1, n, spacing=SPACING, prefix="q"), MockDevice)
    seq.declare_channel("r", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(DURATION, OMEGA, DELTA, 0.0), "r")
    noise = pulser.devices.Device.from_abstract_repr(open(FRESNEL_SPECS).read()).default_noise_model if noisy else None
    config = mps_config(noise, n_traj if noisy else 1, gpu=False)
    r = np.abs(np.arange(n)[:, None] - np.arange(n)[None]).astype(float)
    with np.errstate(divide="ignore"):
        J = np.where(r > 0, J0 / r ** 3, 0.0)
    stack = torch.as_tensor(np.stack([a * J for a in anisotropy]))
    sds = heisenberg_samples(list(PulserData(sequence=seq, config=config, dt=DT).get_sequences()), stack)
    return sds, config, noise


def mps_config(noise, n_traj, gpu):
    from emu_mps import MPSConfig, Occupation
    return MPSConfig(dt=DT, noise_model=noise, n_trajectories=n_traj, optimize_qubit_ordering=False, gpu=gpu,
                     log_level=logging.WARNING, observables=[Occupation(evaluation_times=FRACTIONS)])


def run_mps(sds, noise, gpu):
    import torch
    from emu_mps import MPSBackend

    config = mps_config(noise, len(sds), gpu)
    t0 = time.perf_counter()
    occ = [torch.stack([torch.as_tensor(o) for o in MPSBackend._run_from_sequence_data(sd, config).occupation]).real
           for sd in sds]
    return time.perf_counter() - t0, torch.stack(occ).double().mean(0).numpy()


def run_cheb(sds, engine, noise, n_traj):
    import torch
    from emu_cheb import ChebConfig, Occupation
    from emu_cheb.backend import run_sequence_data

    config = ChebConfig(dt=DT, optimization=engine, noise_model=noise, n_trajectories=n_traj,
                        observables=[Occupation(evaluation_times=FRACTIONS)], log_level=logging.WARNING)
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    sync()
    t0 = time.perf_counter()
    results, raw = run_sequence_data(sds, config)
    sync()
    return time.perf_counter() - t0, torch.stack([torch.as_tensor(o) for o in results.occupation]).double().numpy()


def run(out, sizes, n_traj, codes):
    import torch
    warnings.filterwarnings("ignore")
    gpus = {"cpu": (False,), "gpu": (True,), "all": (False, True)}[codes]
    gpus = tuple(g for g in gpus if not g or torch.cuda.is_available())
    if False in gpus:
        torch.set_num_threads(1)
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["model"], r["noisy"], r["n"], r["code"]) for r in rows}
    engines = ("fast", "turbo", "quench") if codes != "cpu" else ()
    for model, anisotropy in MODELS.items():
        for noisy in (False, True):
            slow = {True: False, False: False}  # emu-mps on GPU / CPU over its budget at a smaller n
            for n in sizes:
                sds, _, noise = samples(n, anisotropy, noisy, n_traj)
                reference = None
                for gpu in gpus:
                    code = f"emu-mps ({'GPU' if gpu else 'CPU'})"
                    if slow[gpu] or (model, noisy, n, code) in done:
                        continue
                    seconds, occ = run_mps(sds[:MPS_TRAJ] if noisy else sds, noise, gpu)
                    slow[gpu] = seconds > MPS_BUDGET
                    seconds *= len(sds) / MPS_TRAJ if noisy else 1
                    reference = occ if reference is None else reference
                    rows.append(dict(model=model, noisy=noisy, n=n, code=code, seconds=seconds, n_traj=len(sds),
                                     timed_traj=MPS_TRAJ if noisy else 1))
                    print(rows[-1], flush=True)
                for engine in engines:
                    if (model, noisy, n, engine) in done or (noisy and engine == "quench"):
                        continue
                    run_cheb(sds, engine, noise, len(sds))  # untimed: compiles this n's kernels
                    seconds, occ = run_cheb(sds, engine, noise, len(sds))
                    row = dict(model=model, noisy=noisy, n=n, code=engine, seconds=seconds, n_traj=len(sds),
                               timed_traj=len(sds))
                    if not noisy and reference is not None:
                        row["max_diff_vs_mps"] = float(np.abs(occ - reference).max())
                    rows.append(row)
                    print(row, flush=True)
                json.dump(rows, open(out, "w"), indent=1)  # after every n: a requeued job resumes from here


STYLE = {  # code: (colour, marker, line style, label)
    "emu-mps (CPU)": ("#00B050", "s", "--", "emu-mps CPU"),
    "emu-mps (GPU)": ("#00B050", "s", "-", "emu-mps GPU"),
    "fast": ("#FFC000", "o", "-", "emu_cheb fast"),
    "turbo": ("#0070C0", "o", "-", "emu_cheb turbo"),
    "quench": ("#D36BC6", "^", "-", "emu_cheb quench"),
}


def plot(outs, figure):
    """2 x 2 panels (model x noise), wall time against n, labels at the line ends, and the speed-up of the fastest
    emu_cheb engine over the fastest emu-mps at the largest n both ran."""
    import runpy

    import matplotlib.pyplot as plt
    runpy.run_path(os.path.expanduser("~/.claude/skills/sokolov-figure-style/scripts/mplfonts.py"))
    rows = [r for out in outs for r in json.load(open(out))]
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.9), sharex=True)
    xmax = max(r["n"] for r in rows)
    for col, model in enumerate(MODELS):
        for row, noisy in enumerate((False, True)):
            ax = axes[row, col]
            sel = [r for r in rows if r["model"] == model and r["noisy"] == noisy]
            ends = []
            for code, (colour, marker, ls, label) in STYLE.items():
                pts = sorted((r["n"], r["seconds"]) for r in sel if r["code"] == code)
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, y, ls, color=colour, marker=marker, markersize=3, linewidth=1.2)
                    ends.append([np.log10(y[-1]), x[-1], label, colour])
            ax.set_yscale("log")
            lo, hi = ax.get_ylim()
            gap = 0.075 * (np.log10(hi) - np.log10(lo))  # labels at least this far apart (decades)
            ends.sort()
            for k in range(1, len(ends)):
                ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
            for ly, x, label, colour in ends:
                ax.annotate(label, (x, 10 ** ly), xytext=(5, 0), textcoords="offset points", va="center",
                            fontsize=6.5, color=colour, annotation_clip=False)
            best = {}
            for r in sel:
                kind = "mps" if r["code"].startswith("emu-mps") else "cheb"
                best[r["n"], kind] = min(best.get((r["n"], kind), np.inf), r["seconds"])
            common = [n for n, kind in best if kind == "mps" and (n, "cheb") in best]
            if common:
                n = max(common)
                slow, fast = best[n, "mps"], best[n, "cheb"]
                ax.annotate("", xy=(n, fast * 1.15), xytext=(n, slow / 1.15),
                            arrowprops=dict(arrowstyle="<->", color="#7F7F7F", lw=0.8, shrinkA=0, shrinkB=0))
                ax.annotate(f"{slow / fast:.0f}x", (n, (slow * fast) ** 0.5), xytext=(-4, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=7, color="#404040")
            traj = f", {sel[0]['n_traj']} trajectories" if noisy and sel else ""
            ax.set_title(f"{model}, {'FRESNEL noise' if noisy else 'noiseless'}{traj}", loc="left")
            ax.set_xlim(right=xmax + 0.45 * xmax)  # room for the labels
            ax.set_xticks(sorted({r["n"] for r in rows}))
            if col == 0:
                ax.set_ylabel("wall time (s)")
            if row == 1:
                ax.set_xlabel("atoms n")
    fig.savefig(figure + ".pdf", bbox_inches="tight")
    fig.savefig(figure + ".png", dpi=300, bbox_inches="tight")
    print("wrote", figure + ".pdf", figure + ".png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "plot"))
    parser.add_argument("out", nargs="+", help="run: one JSON; plot: one or more")
    parser.add_argument("--figure", default="cheb_vs_mps")
    parser.add_argument("--codes", choices=("cpu", "gpu", "all"), default="all",
                        help="cpu: emu-mps on CPU only; gpu: emu-mps on GPU and emu_cheb")
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 6, 8, 10, 12, 14, 16])
    parser.add_argument("--traj", type=int, default=100)
    args = parser.parse_args()
    if args.action == "run":
        run(args.out[0], args.sizes, args.traj, args.codes)
    else:
        plot(args.out, args.figure)
