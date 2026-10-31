"""Wall time of emu_cheb's engines (quench, fast, turbo) against emu-mps and emu-sv, XY, Heisenberg and Rydberg chains,
noiseless and with FRESNEL's noise model. Writes a JSON of timings, then a figure from it.

Every code runs the very same pulser SequenceData samples (PulserData of one Rydberg-channel sequence, one sample per
trajectory), with the sequence's interaction replaced by a coupling stack [Jxx, Jyy, Jzz] (heisenberg_samples):
    XY:         Jxx = Jyy = J0 (a / r)^3, Jzz = 0
    Heisenberg: [Jxx, Jyy, Jzz] = (1.0, 0.7, 1.3) J0 (a / r)^3
or, for Rydberg, kept (the sequence's own C6 / r^6 n_i n_j)
(all pairs, chain of spacing a), constant drive Omega, delta for DURATION ns from the ground state. Noise: FRESNEL's
default model (dephasing, relaxation, SPAM; calibrated on the ground-Rydberg transition, a stand-in for these models;
pulser's own XY channel does not support relaxation, hence the coupling stack on the Rydberg channel for both).
emu-mps: MPSBackend._run_from_sequence_data per trajectory (the route of emu-mps' Heisenberg mode), dt = DT; with noise,
TIMED_TRAJ trajectories are timed and the time is scaled to N_TRAJ (emu-mps' cost is linear in the trajectories).
emu-sv: SVBackend._run_from_sequence_data, dt = DT; with noise either Monte Carlo (one trajectory per
sample, timed and scaled as emu-mps) or Lindblad (ONE density-matrix run, the exact average: not scaled; n <=
LINDBLAD_MAX_N, its Krylov vectors are 4^n). Noiseless, emu-sv (else emu-mps) is the reference of the cross-check.
The baselines run on CPU with one thread (pasqal-dgx CPU node, emu-mps XY n = 10: 11.5 s with 1 thread, 28 s with 8),
in their own job (--codes cpu): on
a shared GPU node its threads competed with other jobs (82 s per noisy n = 4 trajectory instead of 2.4 s).
emu_cheb: emu_cheb.backend.run_sequence_data on all N_TRAJ samples at once ("quench" only noiseless); each engine runs
once untimed at every n first (Triton compiles one kernel per n). Noiseless results are cross-checked: max |<n_i>
difference| between the reference and each engine is stored (max_diff_vs_ref, with the reference's name).

Usage (repo root):  python examples/emu_cheb/benchmarks/cheb_vs_mps.py run out.json [--codes cpu|gpu|all] [--sizes ...]
                                                                       [--models Rydberg ...]
    A run resumes from out.json: it skips the rows it has and the codes that went over BUDGET.
                    python examples/emu_cheb/benchmarks/cheb_vs_mps.py plot cpu.json gpu.json --figure name  (-> .pdf/.png)
                    python examples/emu_cheb/benchmarks/cheb_vs_mps.py extrapolate cpu.json gpu.json --figure name
Results of the A100 runs (jobs 1696963/1696964, n <= 16; 1705077/1705078, emu-sv, Rydberg and n <= 20):
examples/emu_cheb/benchmarks/cheb_vs_mps_data/.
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
MODELS = {"XY": (1.0, 1.0, 0.0), "Heisenberg": (1.0, 0.7, 1.3), "Rydberg": None}  # None: the sequence's own C6 / r^6
TIMED_TRAJ = 5
BUDGET = 600.0  # s of measured run time: a baseline stops growing n once one setting took longer than this
LINDBLAD_MAX_N = 12  # emu-sv's density matrix: 4^12 complex128 = 256 MB per Krylov vector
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
    sds = list(PulserData(sequence=seq, config=config, dt=DT).get_sequences())
    if anisotropy is None:
        return sds, config, noise
    r = np.abs(np.arange(n)[:, None] - np.arange(n)[None]).astype(float)
    with np.errstate(divide="ignore"):
        J = np.where(r > 0, J0 / r ** 3, 0.0)
    stack = torch.as_tensor(np.stack([a * J for a in anisotropy]))
    return heisenberg_samples(sds, stack), config, noise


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


def run_sv(sds, noise, gpu, solver):
    import torch
    from emu_sv import Occupation, SVBackend, SVConfig

    config = SVConfig(dt=DT, noise_model=noise, gpu=gpu, solver=solver, log_level=logging.WARNING,
                      observables=[Occupation(evaluation_times=FRACTIONS)])
    t0 = time.perf_counter()
    occ = [torch.stack([torch.as_tensor(o) for o in SVBackend._run_from_sequence_data(sd, config).occupation]).real
           for sd in sds]
    return time.perf_counter() - t0, torch.stack(occ).double().mean(0).cpu().numpy()


def baselines(noisy, n, gpus):
    """(code, runner(sds, noise), samples timed, time scaled to all samples) of the codes emu_cheb is compared with;
    the first noiseless one is the reference of the cross-check."""
    from emu_sv import Solver

    timed = TIMED_TRAJ if noisy else 1
    out = []
    for gpu in gpus:
        dev = "GPU" if gpu else "CPU"
        if not noisy:
            out.append((f"emu-sv ({dev})", lambda s, z, g=gpu: run_sv(s, z, g, Solver.DEFAULT), 1, False))
        else:
            out.append((f"emu-sv MC ({dev})", lambda s, z, g=gpu: run_sv(s, z, g, Solver.MONTECARLO), timed, True))
            if n <= LINDBLAD_MAX_N:  # one density-matrix run is the exact average: not scaled
                out.append((f"emu-sv Lindblad ({dev})", lambda s, z, g=gpu: run_sv(s, z, g, Solver.LINDBLAD), 1, False))
        out.append((f"emu-mps ({dev})", lambda s, z, g=gpu: run_mps(s, z, g), timed, noisy))
    return out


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


def measured(row):
    """Seconds a row's run actually took (rows of the first runs, emu-mps only, have no run_seconds: their time was
    scaled from timed_traj to n_traj)."""
    return row.get("run_seconds", row["seconds"] * row["timed_traj"] / row["n_traj"])


def run(out, sizes, n_traj, codes, models):
    import torch
    warnings.filterwarnings("ignore")
    gpus = {"cpu": (False,), "gpu": (True,), "all": (False, True)}[codes]
    gpus = tuple(g for g in gpus if not g or torch.cuda.is_available())
    if False in gpus:
        torch.set_num_threads(1)
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["model"], r["noisy"], r["n"], r["code"]) for r in rows}
    engines = ("fast", "turbo", "quench") if codes != "cpu" else ()
    for model in models:
        anisotropy = MODELS[model]
        for noisy in (False, True):
            slow = {r["code"] for r in rows  # baselines over the budget at a smaller n, also in an earlier run
                    if r["model"] == model and r["noisy"] == noisy and measured(r) > BUDGET}
            for n in sizes:
                sds, _, noise = samples(n, anisotropy, noisy, n_traj)
                reference = None  # (code, occupations)
                for code, runner, timed, scaled in baselines(noisy, n, gpus):
                    if code in slow or (model, noisy, n, code) in done:
                        continue
                    run_seconds, occ = runner(sds[:timed], noise)
                    if run_seconds > BUDGET:
                        slow.add(code)
                    seconds = run_seconds * (len(sds) / timed if scaled else 1)
                    reference = (code, occ) if reference is None else reference
                    rows.append(dict(model=model, noisy=noisy, n=n, code=code, seconds=seconds, n_traj=len(sds),
                                     timed_traj=timed, run_seconds=run_seconds))
                    print(rows[-1], flush=True)
                for engine in engines:
                    if (model, noisy, n, engine) in done or (noisy and engine == "quench"):
                        continue
                    run_cheb(sds, engine, noise, len(sds))  # untimed: compiles this n's kernels
                    seconds, occ = run_cheb(sds, engine, noise, len(sds))
                    row = dict(model=model, noisy=noisy, n=n, code=engine, seconds=seconds, n_traj=len(sds),
                               timed_traj=len(sds))
                    if not noisy and reference is not None:
                        row["reference"], row["max_diff_vs_ref"] = reference[0], float(np.abs(occ - reference[1]).max())
                    rows.append(row)
                    print(row, flush=True)
                json.dump(rows, open(out, "w"), indent=1)  # after every n: a requeued job resumes from here


STYLE = {  # code: (colour, marker, line style, label)
    "emu-mps (CPU)": ("#00B050", "s", "--", "emu-mps CPU"),
    "emu-mps (GPU)": ("#00B050", "s", "-", "emu-mps GPU"),
    "emu-sv (CPU)": ("#ED7D31", "D", "--", "emu-sv CPU"),
    "emu-sv (GPU)": ("#ED7D31", "D", "-", "emu-sv GPU"),
    "emu-sv MC (CPU)": ("#ED7D31", "D", "--", "emu-sv MC CPU"),
    "emu-sv MC (GPU)": ("#ED7D31", "D", "-", "emu-sv MC GPU"),
    "emu-sv Lindblad (CPU)": ("#7F7F7F", "v", "--", "emu-sv Lindblad CPU"),
    "emu-sv Lindblad (GPU)": ("#7F7F7F", "v", "-", "emu-sv Lindblad GPU"),
    "fast": ("#FFC000", "o", "-", "emu_cheb fast"),
    "turbo": ("#0070C0", "o", "-", "emu_cheb turbo"),
    "quench": ("#D36BC6", "^", "-", "emu_cheb quench"),
}


def plot(outs, figure, max_n=None):
    """2 x models panels (noise x model), wall time against n, labels at the line ends, and the speed-up of the fastest
    emu_cheb engine over the fastest other code at the largest n both ran."""
    import runpy

    import matplotlib.pyplot as plt
    runpy.run_path(os.path.expanduser("~/.claude/skills/sokolov-figure-style/scripts/mplfonts.py"))
    rows = [r for out in outs for r in json.load(open(out)) if max_n is None or r["n"] <= max_n]
    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    fig, axes = plt.subplots(2, len(models), figsize=(2.75 * len(models), 3.9), sharex=True, squeeze=False)
    xmax = max(r["n"] for r in rows)
    for col, model in enumerate(models):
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
            ends.sort()  # stack all labels (lines ending at different n too), then shift them back inside the axes
            for k in range(1, len(ends)):
                ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
            over = ends[-1][0] - (np.log10(hi) - gap / 2) if ends else 0
            for e in ends:
                e[0] -= max(over, 0)
            for ly, x, label, colour in ends:
                ax.annotate(label, (x, 10 ** ly), xytext=(5, 0), textcoords="offset points", va="center",
                            fontsize=6.5, color=colour, annotation_clip=False,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.2))
            best = {}
            for r in sel:
                kind = "mps" if r["code"].startswith("emu-") else "cheb"  # "mps": any baseline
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


FAMILIES = {"emu_cheb": "#0070C0", "emu-sv": "#ED7D31", "emu-mps": "#00B050"}
DENSE_MAX_N = 26  # emu_cheb / emu-sv state vector on a 40 GB A100 (emu_cheb/README.md)


def family(code):
    return "emu-mps" if code.startswith("emu-mps") else "emu-sv" if code.startswith("emu-sv") else "emu_cheb"


def extrapolate(outs, figure, n_max=100):
    """Measured wall time of each family's fastest code (solid) and its extrapolation to n_max (dotted), per panel.
    Dense codes (emu_cheb, emu-sv): t_last g^(n - n_last), g fitted on the last 3 points, at least 2 (the state
    doubles per atom); hatched past DENSE_MAX_N, where the state no longer fits. emu-mps: power law fitted on n >= 12,
    i.e. assuming the bond dimension stays as bounded as in the measured range. Lindblad (n <= LINDBLAD_MAX_N) is
    not extrapolated. The first n where emu-mps' extrapolation beats emu_cheb's is marked.
    ponytail: 3-point fits, no uncertainty band; fit t = a + b n^p 2^n if the crossover needs error bars."""
    import runpy

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    runpy.run_path(os.path.expanduser("~/.claude/skills/sokolov-figure-style/scripts/mplfonts.py"))
    rows = [r for out in outs for r in json.load(open(out))]
    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    grid = np.arange(4, n_max + 1)
    fig, axes = plt.subplots(2, len(models), figsize=(2.75 * len(models), 3.9), sharex=True, squeeze=False)
    for col, model in enumerate(models):
        for row, noisy in enumerate((False, True)):
            ax = axes[row, col]
            sel = [r for r in rows if r["model"] == model and r["noisy"] == noisy]
            ext = {}
            for fam, colour in FAMILIES.items():
                best = {}
                for r in sel:
                    if family(r["code"]) == fam:
                        best[r["n"]] = min(best.get(r["n"], np.inf), r["seconds"])
                x = sorted(best)
                ax.plot(x, [best[n] for n in x], "-", color=colour, marker="o", markersize=2.5, linewidth=1.2)
                curves = []
                for code in {r["code"] for r in sel if family(r["code"]) == fam and "Lindblad" not in r["code"]}:
                    pts = sorted((r["n"], r["seconds"]) for r in sel if r["code"] == code)
                    n, t = map(np.array, zip(*pts))
                    if fam == "emu-mps":
                        p, c = np.polyfit(np.log(n[n >= 12]), np.log(t[n >= 12]), 1)
                        curve = np.exp(c) * grid ** p
                    else:
                        g = max(np.exp(np.polyfit(n[-3:], np.log(t[-3:]), 1)[0]), 2.0)
                        curve = t[-1] * g ** (grid - n[-1])
                    curves.append(np.where(grid >= n[-1], curve, np.inf))
                ext[fam] = np.min(curves, axis=0)
                start = grid >= max(x)
                ax.plot(grid[start], ext[fam][start], ":", color=colour, linewidth=1.2)
            ax.set_yscale("log")
            ax.set_ylim(1e-2 if not noisy else 1e-1, 1e7)
            ax.axvspan(DENSE_MAX_N, n_max, facecolor="none", edgecolor="#D9D9D9", hatch="////", linewidth=0)
            cross = grid[(grid > 20) & (ext["emu-mps"] < ext["emu_cheb"])]
            if len(cross):
                n = cross[0]
                ax.plot(n, ext["emu-mps"][grid == n], "o", markersize=5, markerfacecolor="none", color="#404040")
                ax.annotate(f"crossover n ≈ {n}", (n, ext["emu-mps"][grid == n][0]), xytext=(6, -10),
                            textcoords="offset points", fontsize=7, color="#404040")
            traj = f", {sel[0]['n_traj']} trajectories" if noisy and sel else ""
            ax.set_title(f"{model}, {'FRESNEL noise' if noisy else 'noiseless'}{traj}", loc="left")
            ax.set_xlim(0, n_max)
            if col == 0:
                ax.set_ylabel("wall time (s)")
            if row == 1:
                ax.set_xlabel("atoms n")
    handles = [Line2D([], [], color=c, linewidth=1.2, label=f) for f, c in FAMILIES.items()]
    handles += [Line2D([], [], color="#7F7F7F", marker="o", markersize=2.5, label="measured (fastest code)"),
                Line2D([], [], color="#7F7F7F", ls=":", label="extrapolated"),
                plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="#D9D9D9", hatch="////",
                              label=f"state vector > 40 GB (n > {DENSE_MAX_N})")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    fig.savefig(figure + ".pdf", bbox_inches="tight")
    fig.savefig(figure + ".png", dpi=300, bbox_inches="tight")
    print("wrote", figure + ".pdf", figure + ".png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "plot", "extrapolate"))
    parser.add_argument("out", nargs="+", help="run: one JSON; plot: one or more")
    parser.add_argument("--figure", default="cheb_vs_mps")
    parser.add_argument("--codes", choices=("cpu", "gpu", "all"), default="all",
                        help="cpu: emu-mps / emu-sv on CPU only; gpu: emu-mps / emu-sv on GPU and emu_cheb")
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 6, 8, 10, 12, 14, 16])
    parser.add_argument("--traj", type=int, default=100)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--max-n", type=int, help="plot: only n <= max_n")
    args = parser.parse_args()
    if args.action == "run":
        run(args.out[0], args.sizes, args.traj, args.codes, args.models)
    elif args.action == "plot":
        plot(args.out, args.figure, args.max_n)
    else:
        extrapolate(args.out, args.figure)
