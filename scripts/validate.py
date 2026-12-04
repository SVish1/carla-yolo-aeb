"""Scenario-based validation of the AEB function (no GPU, no CARLA needed).

Runs every scenario of the default suite N times with different random seeds
(sensor noise, missed / ghost detections, object height) for several
configuration variants, then writes:

    results/sim/runs.csv          one row per run
    results/sim/summary.csv       one row per (variant, scenario)
    docs/validation_report.md     tables + plots (docs/img/*.png)

The exit code is non-zero if the baseline violates an acceptance criterion, so
the script doubles as a regression gate in CI.

    python scripts/validate.py            # full run (20 seeds)
    python scripts/validate.py --runs 5   # quick
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aeb.config import Config, load_config  # noqa: E402
from aeb.perception import CameraModel, RangeEstimator  # noqa: E402
from aeb.scenarios import by_name, default_suite  # noqa: E402
from aeb.sim import KinematicSim  # noqa: E402

# Chart styling (validated categorical palette, light surface)
C_BLUE, C_ORANGE, C_AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# ------------------------------------------------------------------ variants
def variant_configs(base: Config) -> dict:
    v = {"baseline": base}

    c = copy.deepcopy(base)
    c.perception.pitch_comp_deg_per_mps2 = 0.0
    v["no_pitch_comp"] = c

    c = copy.deepcopy(base)
    c.perception.range_method = "ground_plane"
    v["ground_plane_only"] = c

    c = copy.deepcopy(base)
    c.perception.range_method = "known_height"
    v["known_height_only"] = c

    c = copy.deepcopy(base)  # bad weather / night: noisier boxes, more misses and clutter, slower
    c.sim.bbox_noise_px = 3.0
    c.sim.detection_prob = 0.75
    c.sim.false_positive_rate = 0.10
    c.sim.latency_frames = 4
    v["degraded_perception"] = c
    return v


# ------------------------------------------------------------------ running
def run_all(variants: dict, runs: int):
    rows = []
    for vname, cfg in variants.items():
        t0 = time.time()
        for sc in default_suite():
            for seed in range(runs):
                r = KinematicSim(cfg, seed).run(sc)
                d = asdict(r)
                d.pop("trace")
                d["variant"] = vname
                rows.append(d)
        print(f"  {vname:22s} {len(default_suite()) * runs} runs in {time.time() - t0:5.1f} s")
    return rows


def summarise(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["variant"], r["scenario"])].append(r)
    out = []
    for (variant, scenario), rs in groups.items():
        c = Counter(r["outcome"] for r in rs)
        n = len(rs)
        ttcb = [r["ttc_at_first_brake"] for r in rs
                if r["ttc_at_first_brake"] is not None and math.isfinite(r["ttc_at_first_brake"])]
        gaps = [r["min_gap"] for r in rs if not math.isnan(r["min_gap"]) and not r["collided"]]
        out.append({
            "variant": variant, "scenario": scenario, "family": rs[0]["family"],
            "ego_kmh": round(rs[0]["ego_speed0_kmh"]), "expect_brake": rs[0]["expect_brake"], "n": n,
            "avoided": c["AVOIDED"], "mitigated": c["MITIGATED"], "fail": c["FAIL"],
            "pass_fp": c["PASS"], "false_activation": c["FALSE_ACTIVATION"],
            "mean_impact_kmh": round(statistics.mean(r["impact_speed_rel_kmh"] for r in rs), 1),
            "max_impact_kmh": round(max(r["impact_speed_rel_kmh"] for r in rs), 1),
            "median_ttc_first_brake": round(statistics.median(ttcb), 2) if ttcb else "",
            "mean_stop_gap": round(statistics.mean(gaps), 2) if gaps else "",
        })
    return out


def family_table(summary, variant):
    fam = defaultdict(lambda: Counter())
    for s in summary:
        if s["variant"] != variant:
            continue
        f = fam[s["family"]]
        f["n"] += s["n"]
        for k in ("avoided", "mitigated", "fail", "pass_fp", "false_activation"):
            f[k] += s[k]
    return fam


# ------------------------------------------------------------------ acceptance
def acceptance(summary):
    """Acceptance criteria for the baseline configuration."""
    problems = []
    for s in summary:
        if s["variant"] != "baseline":
            continue
        if not s["expect_brake"] and s["false_activation"] > 0:
            problems.append(f"{s['scenario']}: {s['false_activation']} false activations")
        if s["expect_brake"] and s["fail"] > 0:
            problems.append(f"{s['scenario']}: {s['fail']} runs without sufficient mitigation")
        if s["expect_brake"] and s["ego_kmh"] <= 60 and s["family"] in ("CCRs", "CCRm") \
                and s["avoided"] < s["n"]:
            problems.append(f"{s['scenario']}: collision at <= 60 km/h")
    return problems


# ------------------------------------------------------------------ plots
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_impact(summary, path):
    import matplotlib.pyplot as plt
    fams = ["CCRs", "CPNA"]  # CCRm / CCRb / CPFA are avoided at every speed in all variants shown
    variants = [("degraded_perception", C_AQUA, "^"), ("no_pitch_comp", C_ORANGE, "s"),
                ("baseline", C_BLUE, "o")]  # baseline drawn last, on top
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, fam in zip(axes, fams):
        for vname, col, mk in variants:
            pts = sorted((s["ego_kmh"], s["mean_impact_kmh"]) for s in summary
                         if s["variant"] == vname and s["family"] == fam)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2, marker=mk,
                    ms=6, mec="white", mew=1.5, label=vname.replace("_", " "))
        ax.set_title(fam, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("ego speed (km/h)", color=INK2, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("mean relative impact speed (km/h)", color=INK2, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    axes[0].legend(h[::-1], l[::-1], frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Impact speed vs. test speed (0 = collision avoided in every run)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_timeseries(cfg, path):
    import matplotlib.pyplot as plt
    names = ["CCRs_60", "CCRb_6ms2_12m", "CPNA_40"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 7), sharex="col")
    for j, name in enumerate(names):
        r = KinematicSim(cfg, 0).run(by_name(name), keep_trace=True)
        tr = {k: np.array(v, dtype=float) for k, v in r.trace.items()}
        t = tr["t"]
        axes[0, j].plot(t, tr["ego_v"] * 3.6, color=C_BLUE, lw=2)
        axes[0, j].set_title(f"{name}  ->  {r.outcome}", color=INK, fontsize=10, loc="left")
        ttc_t = np.where(np.isfinite(tr["ttc_true"]), tr["ttc_true"], np.nan)
        ttc_e = np.where(np.isfinite(tr["ttc_est"]), tr["ttc_est"], np.nan)
        axes[1, j].plot(t, ttc_t, color=C_BLUE, lw=2, label="ground truth")
        axes[1, j].plot(t, ttc_e, color=C_ORANGE, lw=2, label="estimated (camera)")
        for thr in (cfg.aeb.ttc_warning, cfg.aeb.ttc_partial, cfg.aeb.ttc_full):
            axes[1, j].axhline(thr, color=INK2, lw=0.8, ls="--")
        axes[1, j].set_ylim(0, 5)
        axes[2, j].step(t, tr["brake"], color=C_BLUE, lw=2, where="post")
        axes[2, j].set_ylim(-0.05, 1.1)
        axes[2, j].set_xlabel("time (s)", color=INK2, fontsize=9)
        for i in range(3):
            _style(axes[i, j])
    axes[0, 0].set_ylabel("ego speed (km/h)", color=INK2, fontsize=9)
    axes[1, 0].set_ylabel("TTC (s)", color=INK2, fontsize=9)
    axes[2, 0].set_ylabel("brake request", color=INK2, fontsize=9)
    axes[1, 0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1, 2].text(t[-1], cfg.aeb.ttc_warning, " FCW", color=INK2, fontsize=7, va="bottom", ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def range_error_study(cfg, n=400, seed=0):
    """Monte Carlo of monocular range error vs distance for the three methods (car target)."""
    rng = np.random.default_rng(seed)
    cam_true = CameraModel(cfg.camera)
    bins = np.arange(5, 80, 5)
    res = {}
    for method in ("ground_plane", "known_height", "fused"):
        pc = copy.deepcopy(cfg.perception)
        pc.range_method = method
        est = RangeEstimator(cfg.camera, pc)
        rmse = []
        for r in bins:
            errs = []
            for _ in range(n):
                h = 1.5 * np.clip(1 + rng.normal(0, cfg.sim.height_spread), 0.8, 1.2)
                cam_true.pitch = math.radians(rng.normal(0, 0.3))  # road slope / body pitch
                d = cam_true.project_box(r, 0.0, h, 1.8)
                d.label = "car"
                for a in ("x1", "y1", "x2", "y2"):
                    setattr(d, a, getattr(d, a) + rng.normal(0, cfg.sim.bbox_noise_px))
                m = est.estimate(d)
                if m is not None:
                    errs.append(m.range_m - r)
            rmse.append(float(np.sqrt(np.mean(np.square(errs)))) if errs else np.nan)
        res[method] = rmse
    return bins, res


def plot_range_error(bins, res, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for (m, col, mk) in (("ground_plane", C_ORANGE, "s"), ("known_height", C_AQUA, "^"),
                         ("fused", C_BLUE, "o")):
        ax.plot(bins, res[m], color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.5,
                label=m.replace("_", " "))
    ax.set_xlabel("true distance (m)", color=INK2, fontsize=9)
    ax.set_ylabel("range RMSE (m)", color=INK2, fontsize=9)
    ax.set_title("Monocular range error (1.5 px box noise, 0.3° pitch, 8 % height spread)",
                 color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ report
def write_report(summary, runs, problems, bins, rerr, cfg, path):
    variants = ["baseline", "no_pitch_comp", "ground_plane_only", "known_height_only",
                "degraded_perception"]
    L = []
    L.append("# AEB validation report (kinematic simulation)\n")
    L.append("_Generated by `scripts/validate.py`. Do not edit by hand._\n")
    L.append(f"Each scenario ran **{runs} times** per variant with different random seeds "
             "(box noise, missed and ghost detections, true object height, latency). "
             "The perception → tracking → decision code is the same code that runs in CARLA; "
             "only the camera image + YOLO stage is replaced by a synthetic camera model.\n")
    L.append("**Outcome definitions:** AVOIDED = no contact. MITIGATED = contact with relative "
             "impact speed ≤ 50 % of the initial relative speed. FAIL = otherwise. For "
             "false-positive scenarios, PASS = AEB never brakes (an FCW warning is allowed).\n")

    L.append("## Acceptance (baseline)\n")
    if problems:
        L.append("**FAILED**\n")
        L += [f"- {p}" for p in problems]
    else:
        L.append("**PASSED.** No false activations, no failed brake scenario, and every "
                 "car-to-car rear scenario up to 60 km/h avoided in all runs.")
    L.append("")

    L.append("## Results by scenario family\n")
    L.append("| Variant | " + " | ".join(["CCRs", "CCRm", "CCRb", "CPNA", "CPFA"]) +
             " | False activations |")
    L.append("|---|" + "---|" * 6)
    for v in variants:
        ft = family_table(summary, v)
        cells = []
        for f in ("CCRs", "CCRm", "CCRb", "CPNA", "CPFA"):
            c = ft[f]
            cells.append(f"{100 * c['avoided'] / c['n']:.0f} % avoided"
                         + (f", {c['mitigated']} mit." if c["mitigated"] else "")
                         + (f", **{c['fail']} fail**" if c["fail"] else ""))
        fp = ft["FP"]
        cells.append(f"{fp['false_activation']} / {fp['n']}")
        L.append(f"| `{v}` | " + " | ".join(cells) + " |")
    L.append("")
    L.append("![Impact speed vs test speed](img/impact_speed.png)\n")

    L.append("## Example runs (baseline, seed 0)\n")
    L.append("Dashed lines: TTC thresholds for warning (2.6 s), partial (1.6 s) and full braking "
             "(0.9 s). Full braking can also start earlier from the required-deceleration check.\n")
    L.append("![Time series](img/timeseries.png)\n")

    L.append("## Perception: monocular range accuracy\n")
    L.append("| Distance (m) | " + " | ".join(str(int(b)) for b in bins[::2]) + " |")
    L.append("|---|" + "---|" * len(bins[::2]))
    for m in ("ground_plane", "known_height", "fused"):
        L.append(f"| {m.replace('_', ' ')} RMSE (m) | " +
                 " | ".join(f"{x:.1f}" for x in rerr[m][::2]) + " |")
    L.append("")
    L.append("![Range error](img/range_error.png)\n")

    L.append("## Per-scenario results (baseline)\n")
    L.append("| Scenario | Ego km/h | Avoided | Mitigated | Fail | FP pass | False act. | "
             "Mean impact km/h | Median TTC at 1st brake (s) | Mean stop gap (m) |")
    L.append("|---|" + "---|" * 9)
    for s in summary:
        if s["variant"] != "baseline":
            continue
        L.append(f"| {s['scenario']} | {s['ego_kmh']} | {s['avoided']} | {s['mitigated']} | "
                 f"{s['fail']} | {s['pass_fp']} | {s['false_activation']} | "
                 f"{s['mean_impact_kmh']} | {s['median_ttc_first_brake']} | {s['mean_stop_gap']} |")
    L.append("")
    L.append("## Limitations\n")
    L.append("- The synthetic camera reproduces *geometry and noise statistics* of a detector, not "
             "its real failure modes (occlusion, unusual poses, rain on the lens). The CARLA runner "
             "with real YOLO inference (`carla_runner/`) is meant to cover them; CARLA results are "
             "not committed yet.\n"
             "- Flat road, straight lane, single target per scenario.\n"
             "- Brake model: first-order ramp to 9 m/s²; no ABS or tyre model.\n"
             "- Scenario parameters follow the spirit of the Euro NCAP AEB protocols but are not "
             "a certified test.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=20, help="seeds per scenario and variant")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    base = load_config(args.config)
    out = ROOT / "results" / "sim"
    img = ROOT / "docs" / "img"
    out.mkdir(parents=True, exist_ok=True)
    img.mkdir(parents=True, exist_ok=True)

    print(f"Running {len(default_suite())} scenarios x {args.runs} seeds x 5 variants")
    rows = run_all(variant_configs(base), args.runs)
    summary = summarise(rows)
    for name, data in (("runs.csv", rows), ("summary.csv", summary)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    bins, rerr = range_error_study(base)
    if not args.no_plots:
        plot_impact(summary, img / "impact_speed.png")
        plot_timeseries(base, img / "timeseries.png")
        plot_range_error(bins, rerr, img / "range_error.png")

    problems = acceptance(summary)
    write_report(summary, args.runs, problems, bins, rerr, base, ROOT / "docs" / "validation_report.md")
    print("Report: docs/validation_report.md")
    if problems:
        print("ACCEPTANCE FAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("Acceptance criteria met.")


if __name__ == "__main__":
    main()
