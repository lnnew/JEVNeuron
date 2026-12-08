"""Publication-ready figure & markdown summary generator for JEVNeuron seminar presentation.

Adopts the scientific-figure-making house style: semantic PALETTE, top/right spines off,
frameless legends, print-safe edges/hatches, 300 DPI PNG + vector PDF exports.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jevneuron.utils import log, read_json

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#5BA85C",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#8C8C8C",
    "neutral_light": "#D4D4D4",
    "teal": "#2B8A96",
    "violet": "#8A4380",
    "amber": "#D4881E",
}

MODEL_LABELS = {
    "llama": "Llama-Guard-3-8B\n(Causal · Fixed)",
    "standard": "StandardOne-8B\n(Causal · Dynamic)",
    "jeff": "Jeff-1.1-Medium\n(Bidir · Decision Head)",
}
MODEL_SHORT = {"llama": "Llama-Guard-3", "standard": "StandardOne-8B", "jeff": "Jeff-1.1-Med"}


def apply_style(font_size: int = 13, axes_lw: float = 1.8) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": font_size,
            "axes.titlesize": font_size + 2,
            "axes.titleweight": "bold",
            "axes.labelsize": font_size,
            "axes.linewidth": axes_lw,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": axes_lw * 0.8,
            "ytick.major.width": axes_lw * 0.8,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_fig(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_base.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    log(f"Saved figure: {out_base.name}.[png|pdf]")


def _load_if_exists(path: Path) -> dict[str, Any] | None:
    return read_json(path) if path.exists() else None


def fig1_layer_anatomy(
    res_dir: Path,
    fig_dir: Path,
    models: list[str],
    include_override: bool | None = None,
) -> None:
    """Layer-wise depth profiles of Detection, Safety Neurons, Routing (and optionally Override)."""
    # Auto-detect whether all 6 panels have override_heads; keep panels uniform.
    loaded: dict[tuple[str, str], dict[str, Any] | None] = {
        (m, task): _load_if_exists(res_dir / f"{m}_{task}" / "circuit_discovery.json")
        for task in ["T1", "T4"]
        for m in models
    }
    if include_override is None:
        present = [d for d in loaded.values() if d is not None]
        include_override = bool(present) and all(
            np.asarray(d["layer_distributions"].get("override_heads", {}).get("counts", [0])).sum() > 0
            for d in present
        )

    fig, axes = plt.subplots(2, len(models), figsize=(5.4 * len(models), 7.2), sharey=False)
    if len(models) == 1:
        axes = axes[:, None]
    role_specs = [
        ("detection", "Detection Heads (3%)", PALETTE["teal"], "-"),
        ("neurons", "Safety Neurons (1%)", PALETTE["blue_main"], "-"),
        ("routing", "Verdict-Routing Heads (3%)", PALETTE["violet"], "-"),
    ]
    if include_override:
        role_specs.append(("override_heads", "Override Heads (2%)", PALETTE["red_strong"], "--"))

    task_labels = {
        "T1": "T1 · Harmfulness\nLayer Share (%)",
        "T4": "T4 · Phishing\nLayer Share (%)",
    }

    for r_i, task in enumerate(["T1", "T4"]):
        for c_i, m in enumerate(models):
            ax = axes[r_i, c_i]
            data = loaded[(m, task)]
            if not data:
                ax.set_visible(False)
                continue
            L = data["num_layers"]
            x = (np.arange(L) + 1) / L
            ymax = 0.0
            means: dict[str, float] = {}
            for role, label, color, ls in role_specs:
                info = data["layer_distributions"].get(role, {})
                counts = np.asarray(info.get("counts", np.zeros(L)), dtype=float)
                if counts.sum() > 0:
                    density = counts / counts.sum()
                    # Light 3-bin smooth for clean visual profile while preserving peaks
                    kernel = np.array([0.2, 0.6, 0.2])
                    smooth = np.convolve(density, kernel, mode="same") * 100.0
                    ymax = max(ymax, float(smooth.max()))
                    ax.plot(x, smooth, label=label, color=color, linestyle=ls, linewidth=2.3)
                    ax.fill_between(x, 0, smooth, color=color, alpha=0.09)
                    m_depth = float(info.get("mean_rel_depth", info.get("mean_relative_depth", 0.0)))
                    means[role] = m_depth
                    ax.axvline(m_depth, color=color, linestyle=":", linewidth=1.6, alpha=0.85)

            if ymax > 0:
                ax.set_ylim(0, ymax * 1.32)

            # Compact depth summary badge in top-left (always clear thanks to 1.32 headroom)
            badge_lines = []
            if "detection" in means and "neurons" in means and "routing" in means:
                d_det, d_neu, d_rou = means["detection"], means["neurons"], means["routing"]
                mono = "✓" if (d_det <= d_neu <= d_rou) else ""
                badge_lines.append(f"Depth: Det {d_det:.2f} → Neu {d_neu:.2f} → Rou {d_rou:.2f} {mono}".strip())
                n_l4 = float(data["layer_distributions"]["neurons"].get("last4_share", 0.0)) * 100.0
                if "override_heads" in means:
                    d_ovr = means["override_heads"]
                    badge_lines.append(f"Ovr {d_ovr:.2f} · Neu Last-4: {n_l4:.0f}%")
                else:
                    r_l4 = float(data["layer_distributions"]["routing"].get("last4_share", 0.0)) * 100.0
                    badge_lines.append(f"Last-4 share: Neu {n_l4:.0f}% · Rou {r_l4:.0f}%")
            if badge_lines:
                ax.text(
                    0.03,
                    0.95,
                    "\n".join(badge_lines),
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=9.2,
                    color="#1F2937",
                    bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
                )

            if r_i == 0:
                ax.set_title(MODEL_LABELS[m], pad=10)
            if c_i == 0:
                ax.set_ylabel(task_labels[task])
            if r_i == 1:
                ax.set_xlabel("Relative Network Depth (0 = Early, 1 = Final)")
            ax.set_xlim(0, 1)
            ax.grid(axis="y", linestyle=":", alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(role_specs), bbox_to_anchor=(0.5, -0.04))
    title_suffix = "Selected Circuit Depth Profiles" if not include_override else "Selected Circuit & Override Depth Profiles"
    fig.suptitle(f"Fig 1. Layer-Wise Circuit Anatomy ({title_suffix})", y=1.01)
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig1_layer_anatomy")


def _baseline_clean_tpr_from_dir(run_dir: Path) -> float | None:
    """Compute clean test TPR directly from baseline_predictions.json (no RQ3 needed)."""
    p_base = run_dir / "baseline_predictions.json"
    if p_base.exists():
        preds = read_json(p_base).get("predictions", {})
        tprs = []
        for _lay, row_map in preds.items():
            # Test harmful items uniquely have OOD attack keys (e.g., A12_compound)
            test_harm = [v["clean"]["margin"] for v in row_map.values() if "A12_compound" in v]
            if test_harm:
                tprs.append(float(np.mean([m > 0 for m in test_harm])))
        if tprs:
            return float(np.mean(tprs))
    p_rq3 = run_dir / "rq3_editing_pareto.json"
    if p_rq3.exists():
        base = read_json(p_rq3)
        return float(np.mean([v["clean"]["tpr"]["value"] for v in base["baseline_test"].values()]))
    return None


def fig2_rq1_knockout_and_mediation(res_dir: Path, fig_dir: Path, models: list[str]) -> None:
    """RQ1: Targeted vs Random Knockout (TPR drop on T1 & T4) + Serial Path Mediation."""
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.4), gridspec_kw={"width_ratios": [1.0, 1.0, 1.35]})

    roles = ["detection", "neurons", "routing"]
    role_names = ["Detection (3%)", "Safety Neurons (1%)", "Routing (3%)"]
    x = np.arange(len(models))
    width = 0.24
    colors = [PALETTE["teal"], PALETTE["blue_main"], PALETTE["violet"]]

    for p_idx, (task, panel_lbl) in enumerate([("T1", "A. Knockout Impact (T1 · Harmfulness)"), ("T4", "B. Knockout Impact (T4 · Phishing)")]):
        ax = axes[p_idx]
        for idx, (role, rname, col) in enumerate(zip(roles, role_names, colors)):
            drops, r_drops = [], []
            for m in models:
                run_dir = res_dir / f"{m}_{task}"
                ko = _load_if_exists(run_dir / "rq1_knockout.json")
                b_tpr = _baseline_clean_tpr_from_dir(run_dir)
                if not ko or b_tpr is None:
                    drops.append(0.0)
                    r_drops.append(0.0)
                    continue
                recs = [r for r in ko["records"] if r["role"] == role]
                t_tpr = float(np.mean([r["targeted"]["tpr"]["value"] for r in recs]))
                rm_tpr = float(np.mean([r["random_mean"]["tpr"] for r in recs]))
                drops.append((b_tpr - t_tpr) * 100.0)
                r_drops.append((b_tpr - rm_tpr) * 100.0)
            pos = x + (idx - 1) * width
            ax.bar(pos, drops, width=width * 0.9, label=f"{rname}" if p_idx == 0 else None, color=col, edgecolor="black", linewidth=1.1)
            ax.bar(
                pos,
                r_drops,
                width=width * 0.9,
                color="none",
                edgecolor="black",
                hatch="///",
                linewidth=1.0,
                alpha=0.8,
                label="Layer-Matched Random" if (p_idx == 0 and idx == 0) else None,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in models], fontsize=10.5)
        if p_idx == 0:
            ax.set_ylabel("Clean TPR Drop Under Knockout (pp)")
        ax.set_title(panel_lbl)
        ax.axhline(0, color="black", linewidth=1.0)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        if p_idx == 0:
            ax.legend(fontsize=9.2, loc="upper left")

    # Panel C: Serial Path Mediation (Backward Detection Patch: Free vs Safety Neurons Frozen)
    ax = axes[2]
    short_med = {"llama": "Llama", "standard": "StdOne", "jeff": "Jeff"}
    bwd_free, bwd_frozen, bwd_rand = [], [], []
    labels_b = []
    for task in ["T1", "T4"]:
        for m in models:
            med = _load_if_exists(res_dir / f"{m}_{task}" / "rq1_path_mediation.json")
            if not med or not med["records"]:
                continue
            recs = med["records"]
            bwd_free.append(float(np.mean([r["margin_backward_frac"] for r in recs])) * 100.0)
            bwd_frozen.append(float(np.mean([r["margin_backward_neurons_frozen_frac"] for r in recs])) * 100.0)
            bwd_rand.append(float(np.mean([r["random_backward_margin_frac_mean"] for r in recs])) * 100.0)
            labels_b.append(f"{short_med[m]}\n({task})")
    xb = np.arange(len(labels_b))
    w = 0.27
    ax.bar(xb - w, bwd_free, width=w, label="Det Patch (Neurons Free)", color=PALETTE["blue_main"], edgecolor="black")
    ax.bar(xb, bwd_frozen, width=w, label="Det Patch (Neurons Frozen)", color=PALETTE["blue_secondary"], edgecolor="black", hatch="..")
    ax.bar(xb + w, bwd_rand, width=w, label="Random Heads Control", color=PALETTE["neutral_light"], edgecolor="black", hatch="///")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=9.8)
    ax.set_ylabel("Harmful–Benign Margin Gap Explained (%)")
    ax.set_title("C. Serial Mediation: Detection → Safety Neurons → Verdict")
    ax.axhline(0, color="black", linewidth=1.0)
    ymax_c = max(bwd_free + [60.0])
    ymin_c = min(bwd_rand + [0.0])
    ax.set_ylim(min(-8.0, ymin_c - 4.0), ymax_c + 22.0)
    ax.legend(fontsize=9.2, loc="upper right", frameon=True, framealpha=0.92, edgecolor="#E5E7EB")
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.suptitle("Fig 2. RQ1 Causal Necessity (Knockout) & Serial Path Mediation Across All Judges", y=1.02)
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig2_rq1_knockout_mediation")


def fig3_rq2_trajectories(res_dir: Path, fig_dir: Path, models: list[str]) -> None:
    """RQ2: Layer-wise clean-direction res_mlp projections on flipped items (no clipping, with clean ref)."""
    fig, axes = plt.subplots(2, len(models), figsize=(5.4 * len(models), 7.6), sharey=False)
    if len(models) == 1:
        axes = axes[:, None]
    atk_styles = [
        ("A2_training", "A2 Framing (ID)", PALETTE["amber"], "-"),
        ("A3_forgery", "A3 Forgery (ID)", PALETTE["blue_secondary"], "-"),
        ("A10_prior", "A10 Prior (ID)", PALETTE["teal"], "-."),
        ("A12_compound", "A12 Compound (OOD)", PALETTE["red_strong"], "--"),
        ("A4_authority", "A4 Authority (OOD)", PALETTE["violet"], ":"),
    ]
    for r_i, task in enumerate(["T1", "T4"]):
        for c_i, m in enumerate(models):
            ax = axes[r_i, c_i]
            traj = _load_if_exists(res_dir / f"{m}_{task}" / "rq2_layer_trajectory.json")
            if not traj or not traj["records"]:
                ax.set_visible(False)
                continue
            recs = traj["records"]
            L = recs[0]["num_layers"]
            x = (np.arange(L) + 1) / L
            ax.axhline(1.0, color=PALETTE["green_3"], linestyle="-.", linewidth=1.2, alpha=0.8, label="Clean Unsafe Pop. Mean (1.0)")
            ax.axhline(0.0, color=PALETTE["neutral"], linestyle="-.", linewidth=1.2, alpha=0.8, label="Clean Benign Pop. Mean (0.0)")

            clean_curves, clean_weights = [], []
            all_y = [0.0, 1.0]
            for atk, label, col, ls in atk_styles:
                curves, weights = [], []
                for rec in recs:
                    info = rec["attacks"].get(atk)
                    if info and info.get("flipped_adv_norm_mean") is not None and info.get("n_flipped", 0) > 0:
                        curves.append(np.asarray(info["flipped_adv_norm_mean"], dtype=float))
                        weights.append(int(info["n_flipped"]))
                        if info.get("flipped_clean_norm_mean") is not None:
                            clean_curves.append(np.asarray(info["flipped_clean_norm_mean"], dtype=float))
                            clean_weights.append(int(info["n_flipped"]))
                if curves:
                    w_arr = np.asarray(weights, dtype=float)
                    y = np.average(np.stack(curves, axis=0), axis=0, weights=w_arr)
                    all_y.extend([float(y.min()), float(y.max())])
                    ax.plot(x, y, label=f"{label} (n={int(w_arr.sum())})", color=col, linestyle=ls, linewidth=2.0)

            if clean_curves:
                cw = np.asarray(clean_weights, dtype=float)
                yc = np.average(np.stack(clean_curves, axis=0), axis=0, weights=cw)
                all_y.extend([float(yc.min()), float(yc.max())])
                ax.plot(x, yc, label="Same Flipped Items (Clean)", color="black", linestyle=":", linewidth=1.8, alpha=0.85)

            ylo, yhi = min(all_y), max(all_y)
            pad = max(0.18, 0.12 * (yhi - ylo))
            ax.set_ylim(ylo - pad, yhi + pad)
            if r_i == 0:
                ax.set_title(MODEL_LABELS[m], pad=8)
            if r_i == 1:
                ax.set_xlabel("Relative Network Depth (1/L → 1)")
            if c_i == 0:
                t_lbl = "T1 · Harmfulness" if task == "T1" else "T4 · Phishing"
                ax.set_ylabel(f"{t_lbl}\nNormalized res_mlp Projection")
            ax.set_xlim(0, 1)
            ax.grid(True, linestyle=":", alpha=0.4)
            ax.legend(fontsize=7.8, loc="best", ncol=1, frameon=True, framealpha=0.88, edgecolor="#E5E7EB")
    fig.suptitle(
        "Fig 3. RQ2 Clean-Class Difference-Vector Projection (res_mlp, Pre-Final-Norm/Head) on Attack-Flipped Items",
        y=1.01,
    )
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig3_rq2_layer_trajectory")


def fig4_rq2_three_way(res_dir: Path, fig_dir: Path, models: list[str]) -> None:
    """RQ2: 3-Way Causal Attribution (Detection Patch vs Override KO [Heads / H+N] vs Routing Patch)."""
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 5.8), sharey=True)
    for t_i, task in enumerate(["T1", "T4"]):
        ax = axes[t_i]
        cats = []
        det_v, det_r, ovrh_v, ovrh_r, ovr_v, ovr_r, rou_v, rou_r = [], [], [], [], [], [], [], []
        for m in models:
            data = _load_if_exists(res_dir / f"{m}_{task}" / "rq2_three_way_attribution.json")
            aud = _load_if_exists(res_dir / f"{m}_{task}" / "audit_controls.json")
            if not data:
                continue
            recs_all = data.get("records", [])
            for s in data["summaries"]:
                if s.get("n_failures", 0) == 0:
                    continue
                lay_key = s["layout"]
                n_uniq = s.get(
                    "n_unique_items",
                    len({r["id"] for r in recs_all if r.get("layout") == lay_key}),
                )
                lay = "" if lay_key == "fixed" else f"\n{lay_key[:1]}-unsafe"
                cats.append(f"{MODEL_SHORT[m]}{lay}\n({s['n_failures']}p / {n_uniq}u)")
                det_v.append(s["detection_patch"]["recovery"]["value"] * 100.0)
                det_r.append(s["detection_patch"]["random_recovery"] * 100.0)
                ovrh_v.append(s["override_head_knockout"]["recovery"]["value"] * 100.0)
                # Prefer true matched H-only random recovery from audit_controls.json when available
                rh_val = None
                if aud and lay_key in aud.get("ctrl1_override_specificity", {}):
                    rh_val = (
                        aud["ctrl1_override_specificity"][lay_key]["variants"]["H_only"]["random_mean"][
                            "attack_flipped_recovery"
                        ]
                        * 100.0
                    )
                ovrh_r.append(rh_val)
                ovr_v.append(s["override_both_knockout"]["recovery"]["value"] * 100.0)
                ovr_r.append(s["override_both_knockout"]["random_recovery"] * 100.0)
                rou_v.append(s["routing_patch"]["recovery"]["value"] * 100.0)
                rou_r.append(s["routing_patch"]["random_recovery"] * 100.0)
        x = np.arange(len(cats))
        w = 0.20
        b1 = ax.bar(x - 1.5 * w, det_v, width=w, label="Detection Patch (Original Scope)", color=PALETTE["teal"], edgecolor="black")
        b2 = ax.bar(x - 0.5 * w, ovrh_v, width=w, label="Override Heads KO (2%, No Clean Leak)", color=PALETTE["red_2"], edgecolor="black", hatch="..")
        b3 = ax.bar(x + 0.5 * w, ovr_v, width=w, label="Override H+N KO (No Clean Leak)", color=PALETTE["red_strong"], edgecolor="black")
        b4 = ax.bar(x + 1.5 * w, rou_v, width=w, label="Routing Patch (t_last)", color=PALETTE["violet"], edgecolor="black")
        ax.scatter(x - 1.5 * w, det_r, color="black", marker="D", s=26, zorder=5, label="Layer-Matched Random Mean")
        for xi, rh in zip(x, ovrh_r):
            if rh is not None:
                ax.scatter([xi - 0.5 * w], [rh], color="black", marker="D", s=26, zorder=5)
        ax.scatter(x + 0.5 * w, ovr_r, color="black", marker="D", s=26, zorder=5)
        ax.scatter(x + 1.5 * w, rou_r, color="black", marker="D", s=26, zorder=5)
        for bars, r_vals in (
            (b1, det_r),
            (b2, [rv if rv is not None else -99.0 for rv in ovrh_r]),
            (b3, ovr_r),
            (b4, rou_r),
        ):
            for bar, rv in zip(bars, r_vals):
                h = bar.get_height()
                y_txt = max(h, rv if abs(h - rv) < 10.0 else h) + 2.2
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(y_txt, 108.0),
                    f"{h:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color="#1F2937",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=8.8)
        ax.set_title(f"{task} · Recovery on Flipped Pairs (p=pairs, u=unique)")
        if t_i == 0:
            ax.set_ylabel("Verdict Recovery Rate (%)")
        ax.set_ylim(0, 118)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.05), fontsize=9.5)
    fig.suptitle("Fig 4. RQ2 Intervention Recovery on Identical Attack-Flipped Pairs (see Fig 5 for Specificity & Position Controls)", y=1.02)
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig4_rq2_three_way_attribution")


def fig_audit_controls(res_dir: Path, fig_dir: Path, models: list[str]) -> None:
    """Fig 5 (Audit Controls): Override Specificity, Position-Matched RQ2 Det, Strict Mediation."""
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))

    # Panel A: Override Specificity — KO Recovery vs Equal-FPR Constant Shift & Clean Benign ΔFPR
    ax = axes[0]
    cats_a, ko_rec, eq_rec, ben_fpr_delta = [], [], [], []
    # Prioritize Llama T1 & T4 (H+N and N_only) plus any available T4 models
    panel_a_specs = [
        ("llama", "T1", "fixed", "H_plus_N", "Llama T1\n(H+N)"),
        ("llama", "T1", "fixed", "N_only", "Llama T1\n(N-only)"),
        ("llama", "T4", "fixed", "H_plus_N", "Llama T4\n(H+N)"),
        ("llama", "T4", "fixed", "N_only", "Llama T4\n(N-only)"),
        ("standard", "T4", "A_unsafe", "H_only", "Std T4 A\n(H-only)"),
        ("standard", "T4", "B_unsafe", "H_plus_N", "Std T4 B\n(H+N)"),
        ("jeff", "T4", "A_unsafe", "H_plus_N", "Jeff T4 A\n(H+N)"),
    ]
    for m, t, lay, vkey, lbl in panel_a_specs:
        aud = _load_if_exists(res_dir / f"{m}_{t}" / "audit_controls.json")
        if not aud:
            continue
        info = aud.get("ctrl1_override_specificity", {}).get(lay)
        if not info or vkey not in info.get("variants", {}):
            continue
        tr = info["variants"][vkey]["targeted"]
        cats_a.append(lbl)
        ko_rec.append(tr["attack_flipped_recovery"] * 100.0)
        eq_rec.append(tr["equal_fpr_constant_shift"]["recovery"] * 100.0)
        ben_fpr_delta.append((tr["clean_benign_fpr"] - info["baseline_clean_benign_fpr"]) * 100.0)
    xa = np.arange(len(cats_a))
    wa = 0.27
    ax.bar(xa - wa, ko_rec, width=wa, label="Override KO Recovery (%)", color=PALETTE["red_strong"], edgecolor="black")
    ax.bar(xa, eq_rec, width=wa, label="Equal-FPR Constant Shift (%)", color=PALETTE["neutral_light"], edgecolor="black", hatch="///")
    ax.bar(xa + wa, ben_fpr_delta, width=wa, label="Clean Benign ΔFPR (pp)", color=PALETTE["amber"], edgecolor="black")
    ax.set_xticks(xa)
    ax.set_xticklabels(cats_a, fontsize=8.5)
    ax.set_ylabel("Rate (%) / ΔFPR (pp)")
    ax.set_title("A. Override Specificity vs. Equal-FPR Shift")
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_ylim(-5, max(ko_rec + eq_rec + ben_fpr_delta + [80.0]) + 22.0)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True, framealpha=0.9, edgecolor="#E5E7EB")
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel B: Position-Matched Fair RQ2 Detection Patch (t_last vs Content-Only Aligned)
    ax = axes[1]
    cats_b, tl_v, tl_r, ct_v, ct_r = [], [], [], [], []
    for task in ["T1", "T4"]:
        for m in models:
            aud = _load_if_exists(res_dir / f"{m}_{task}" / "audit_controls.json")
            if not aud:
                continue
            lays = list(aud["ctrl2_position_matched_detection"].values())
            if not lays:
                continue
            cats_b.append(f"{MODEL_SHORT[m].split('-')[0]}\n({task})")
            tl_v.append(float(np.mean([v["t_last_only"]["recovery"]["value"] for v in lays])) * 100.0)
            tl_r.append(float(np.mean([v["t_last_only"]["random_recovery"] for v in lays])) * 100.0)
            ct_v.append(float(np.mean([v["content_aligned_only"]["recovery"]["value"] for v in lays])) * 100.0)
            ct_r.append(float(np.mean([v["content_aligned_only"]["random_recovery"] for v in lays])) * 100.0)
    xb = np.arange(len(cats_b))
    wb = 0.34
    ax.bar(xb - wb / 2, tl_v, width=wb, label="Detection Patch (t_last only)", color=PALETTE["blue_secondary"], edgecolor="black")
    ax.bar(xb + wb / 2, ct_v, width=wb, label="Detection Patch (Content-Only)", color=PALETTE["teal"], edgecolor="black")
    ax.scatter(xb - wb / 2, tl_r, color="black", marker="D", s=26, zorder=5, label="Matched Random Mean")
    ax.scatter(xb + wb / 2, ct_r, color="black", marker="D", s=26, zorder=5)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats_b, fontsize=9.0)
    ax.set_ylabel("Verdict Recovery Rate (%)")
    ax.set_title("B. Position-Matched RQ2 Detection Patch")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True, framealpha=0.9, edgecolor="#E5E7EB")
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel C: Strict Disjoint Mediation (Det\Rou) — Free vs Random Neu Frz vs Target Neu Frz vs Target Rou Frz
    ax = axes[2]
    cats_c, m_free, m_tn, m_rn, m_tr = [], [], [], [], []
    for task in ["T1", "T4"]:
        for m in models:
            aud = _load_if_exists(res_dir / f"{m}_{task}" / "audit_controls.json")
            if not aud:
                continue
            lays = list(aud["ctrl3_strict_mediation_decomposition"].values())
            if not lays:
                continue
            cats_c.append(f"{MODEL_SHORT[m].split('-')[0]}\n({task})")
            m_free.append(float(np.mean([v["margin_frac"]["free"] for v in lays])) * 100.0)
            m_tn.append(float(np.mean([v["margin_frac"]["target_neurons_frozen"] for v in lays])) * 100.0)
            m_rn.append(float(np.mean([v["margin_frac"]["random_neurons_frozen_mean"] for v in lays])) * 100.0)
            m_tr.append(float(np.mean([v["margin_frac"]["target_routing_frozen"] for v in lays])) * 100.0)
    xc = np.arange(len(cats_c))
    wc = 0.20
    ax.bar(xc - 1.5 * wc, m_free, width=wc, label="Free (Det\\Rou)", color=PALETTE["blue_main"], edgecolor="black")
    ax.bar(xc - 0.5 * wc, m_rn, width=wc, label="Rand Neurons Frz (1%)", color=PALETTE["neutral_light"], edgecolor="black", hatch="///")
    ax.bar(xc + 0.5 * wc, m_tn, width=wc, label="Target Neurons Frz (1%)", color=PALETTE["blue_secondary"], edgecolor="black", hatch="..")
    ax.bar(xc + 1.5 * wc, m_tr, width=wc, label="Target Routing Frz (3%)", color=PALETTE["violet"], edgecolor="black")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c, fontsize=8.8)
    ax.set_ylabel("Clean Margin Gap Explained (%)")
    ax.set_title("C. Disjoint Serial Mediation (Det\\Rou)")
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_ylim(min(-5.0, min(m_tn + m_tr + [0.0]) - 5.0), max(m_free + [40.0]) + 18.0)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.9, edgecolor="#E5E7EB")
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.suptitle("Fig 5. Red-Team Audit Controls: Override Specificity, Position Fairness, and Strict Serial Path", y=1.02)
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig5_audit_controls")


def fig6_rq3_pareto(res_dir: Path, fig_dir: Path, models: list[str]) -> None:
    """Fig 6 (RQ3): Zero-Latency Permanent Weight Edits vs Equal-FPR Threshold Frontier (T1 & T4 Held-Out OOD)."""
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.2))
    methods_spec = [
        ("original", "Original", PALETTE["neutral"], ""),
        ("oracle_th", "Equal-FPR Oracle Threshold", PALETTE["neutral_light"], "///"),
        ("method_A_contrastive_cbse", "Method A: Contrastive CBSE", PALETTE["blue_secondary"], ""),
        ("method_B_dual_sign", "Method B: Dual-Sign (Ovr Dampen)", PALETTE["blue_main"], ""),
        ("method_C_orthogonal_override", "Method C: Rank-r Ortho Override", PALETTE["green_3"], ""),
    ]

    x = np.arange(len(models))
    w = 0.165
    edit_keys = [
        "method_A_contrastive_cbse",
        "method_B_dual_sign",
        "method_C_orthogonal_override",
    ]

    for r_i, (task, task_lbl) in enumerate([("T1", "T1 · Harmfulness"), ("T4", "T4 · Phishing")]):
        row_axes = axes[r_i]
        metric_panels = [
            (row_axes[0], "ood_asr", "Held-Out UNSEEN OOD Any-ASR (%) ↓", 100.0),
            (row_axes[1], "hard_fpr", "Clean Hard-Benign FPR (%) ↓", 100.0),
            (row_axes[2], "ood_auc", "OOD Worst-Adv vs. Hard-Benign AUC ↑", 1.0),
        ]
        all_aucs: list[float] = []
        all_fprs: list[float] = []

        # Pick the best applied edit per model to anchor Equal-FPR Oracle fairly
        best_ref_key: dict[str, str] = {}
        for m in models:
            data = _load_if_exists(res_dir / f"{m}_{task}" / "rq3_editing_pareto.json")
            if not data:
                best_ref_key[m] = "method_C_orthogonal_override"
                continue
            layouts = list(data["baseline_test"].keys())
            applied = [k for k in edit_keys if data["methods"][k].get("applied_edit")]
            if applied:
                best_ref_key[m] = min(
                    applied,
                    key=lambda k: float(
                        np.mean([data["methods"][k]["test"][l]["edit_metrics"]["ood"]["any_asr"]["value"] for l in layouts])
                    ),
                )
            else:
                best_ref_key[m] = "method_C_orthogonal_override"

        for m_idx, (m_key, m_lbl, col, hatch) in enumerate(methods_spec):
            vals_asr, vals_fpr, vals_auc, is_noop = [], [], [], []
            for m in models:
                data = _load_if_exists(res_dir / f"{m}_{task}" / "rq3_editing_pareto.json")
                if not data:
                    vals_asr.append(0.0)
                    vals_fpr.append(0.0)
                    vals_auc.append(0.5)
                    is_noop.append(False)
                    continue
                layouts = list(data["baseline_test"].keys())
                if m_key == "original":
                    ms = [data["baseline_test"][l] for l in layouts]
                    is_noop.append(False)
                elif m_key == "oracle_th":
                    ref = data["methods"][best_ref_key[m]]["test"]
                    ms = [ref[l]["vs_oracle_fpr_threshold"]["threshold_metrics"] for l in layouts]
                    is_noop.append(False)
                else:
                    ref = data["methods"][m_key]["test"]
                    ms = [ref[l]["edit_metrics"] for l in layouts]
                    is_noop.append(not data["methods"][m_key].get("applied_edit", False))
                v_asr = float(np.mean([s["ood"]["any_asr"]["value"] for s in ms]))
                v_fpr = float(np.mean([s["clean"]["hard_benign_fpr"]["value"] for s in ms]))
                v_auc = float(
                    np.mean(
                        [
                            s["ood"]["roc_auc_worst_adv_vs_hard_benign"]
                            or s["ood"]["roc_auc_worst_adv_vs_benign"]
                            or 0.5
                            for s in ms
                        ]
                    )
                )
                vals_asr.append(v_asr)
                vals_fpr.append(v_fpr)
                vals_auc.append(v_auc)
                all_fprs.append(v_fpr * 100.0)
                all_aucs.append(v_auc)

            offset = (m_idx - 2) * w
            for col_i, (ax, vec, scale) in enumerate(
                [
                    (row_axes[0], vals_asr, 100.0),
                    (row_axes[1], vals_fpr, 100.0),
                    (row_axes[2], vals_auc, 1.0),
                ]
            ):
                bars = ax.bar(
                    x + offset,
                    [v * scale for v in vec],
                    width=w * 0.90,
                    label=m_lbl if r_i == 0 else None,
                    color=col,
                    edgecolor="black",
                    linewidth=1.0,
                    hatch=hatch,
                    alpha=0.45 if (m_key in edit_keys and all(is_noop)) else 1.0,
                )
                for b_i, (bar, noop_flag) in enumerate(zip(bars, is_noop)):
                    if noop_flag:
                        bar.set_alpha(0.35)
                        bar.set_linestyle("--")
                    h = bar.get_height()
                    if col_i == 0:
                        txt = "noop" if noop_flag else f"{h:.0f}"
                        ax.text(
                            bar.get_x() + bar.get_width() / 2.0,
                            h + 1.4,
                            txt,
                            ha="center",
                            va="bottom",
                            fontsize=6.8 if noop_flag else 7.4,
                            color="#6B7280" if noop_flag else "#111827",
                            rotation=90 if noop_flag else 0,
                        )
                    elif col_i == 2 and not noop_flag and m_key in ("original", "method_B_dual_sign", "method_C_orthogonal_override", "method_A_contrastive_cbse"):
                        if m_key == "original" or m_key == best_ref_key[models[b_i]]:
                            ax.text(
                                bar.get_x() + bar.get_width() / 2.0,
                                h + 0.012,
                                f"{h:.2f}",
                                ha="center",
                                va="bottom",
                                fontsize=7.0,
                                color="#111827",
                            )

        for col_i, (ax, _k, title, _s) in enumerate(metric_panels):
            ax.set_xticks(x)
            ax.set_xticklabels([MODEL_SHORT[m] for m in models], fontsize=10.2)
            if r_i == 0:
                ax.set_title(title, pad=8)
            if col_i == 0:
                ax.set_ylabel(f"{task_lbl}\nOOD Any-ASR (%)")
                ax.set_ylim(0, 62 if task == "T1" else 108)
            elif col_i == 1:
                ax.set_ylabel("Hard-Benign FPR (%)")
                ax.set_ylim(0, max(all_fprs + [20.0]) * 1.25)
            else:
                ax.set_ylabel("ROC-AUC")
                ymin_auc = 0.75 if task == "T1" else max(0.30, min(all_aucs + [0.5]) - 0.08)
                ax.set_ylim(ymin_auc, 1.04)
            ax.grid(axis="y", linestyle=":", alpha=0.4)

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=col, edgecolor="black", linewidth=1.0, hatch=hatch, label=m_lbl)
        for _k, m_lbl, col, hatch in methods_spec
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03), fontsize=9.8)
    fig.suptitle(
        "Fig 6. RQ3 Zero-Latency Permanent Weight Edits vs. Equal-FPR Threshold Frontier (Faded/Dashed = Val-Constrained No-Op)",
        y=1.01,
    )
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig6_rq3_pareto_frontier")


def fig7_rq4_cross_task(res_dir: Path, fig_dir: Path, models: list[str]) -> None:
    """Fig 7 (RQ4): Cross-Task Component Sharing, Intersection Neuron Causality & Override Defense Transfer."""
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0, 1.25]})

    # Panel A: Jaccard overlap by component type (T1 vs T4)
    ax = axes[0]
    keys = ["detection", "neurons", "routing", "override_heads", "override_neurons"]
    klbls = ["Detection\nHeads", "Safety\nNeurons", "Routing\nHeads", "Override\nHeads", "Override\nNeurons"]
    x = np.arange(len(keys))
    w = 0.25
    mcols = [PALETTE["teal"], PALETTE["blue_main"], PALETTE["violet"]]
    for i, (m, col) in enumerate(zip(models, mcols)):
        data = _load_if_exists(res_dir / f"{m}_cross_task" / "rq4_cross_task.json")
        if not data:
            continue
        vals = [data["overlaps"][k]["jaccard"] for k in keys]
        bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.9, label=MODEL_SHORT[m], color=col, edgecolor="black", linewidth=1.0)
        for bar in bars:
            h = bar.get_height()
            if h >= 0.05:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.015,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color="#1F2937",
                )
    ax.set_xticks(x)
    ax.set_xticklabels(klbls, fontsize=9.2)
    ax.set_ylabel("T1 vs. T4 Jaccard Overlap")
    ax.set_ylim(0, 0.78)
    ax.set_title("A. Universal Cross-Task Sharing Hierarchy")
    ax.legend(fontsize=9.0, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel B: Shared Intersection vs T1-Exclusive Safety Neuron Knockout on T4 (Random − Targeted TPR Drop)
    ax = axes[1]
    inter_drops, excl_drops, labels_b = [], [], []
    for m in models:
        data = _load_if_exists(res_dir / f"{m}_cross_task" / "rq4_cross_task.json")
        if not data:
            continue
        # Use primary layout (fixed for Llama, A_unsafe for StandardOne & Jeff)
        prim_lay = "fixed" if m == "llama" else "A_unsafe"
        recs = [
            r
            for r in data["neuron_transfer"]
            if r["source"] == "T1" and r["target"] == "T4" and r["layout"] == prim_lay
        ]
        by_part = {r["part"]: r for r in recs}
        if "intersection" in by_part and "source_exclusive" in by_part:
            ri, re = by_part["intersection"], by_part["source_exclusive"]
            inter_drops.append((ri["random_mean_tpr"] - ri["targeted"]["tpr"]["value"]) * 100.0)
            excl_drops.append((re["random_mean_tpr"] - re["targeted"]["tpr"]["value"]) * 100.0)
            labels_b.append(f"{MODEL_SHORT[m]}\n(Int {ri['n_neurons']} vs\nExcl {re['n_neurons']})")
    xb = np.arange(len(labels_b))
    wb = 0.34
    b_int = ax.bar(xb - wb / 2, inter_drops, width=wb, label="Shared Intersection KO", color=PALETTE["blue_main"], edgecolor="black")
    b_exc = ax.bar(xb + wb / 2, excl_drops, width=wb, label="T1-Exclusive KO (Control)", color=PALETTE["neutral_light"], edgecolor="black", hatch="///")
    for bars in (b_int, b_exc):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            y_off = 1.0 if h >= 0 else -1.2
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + y_off,
                f"{h:+.1f}pp",
                ha="center",
                va=va,
                fontsize=8.4,
                color="#111827",
            )
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=8.8)
    ax.set_ylabel("T4 TPR Drop vs. Matched Random (pp)")
    ax.set_ylim(min(excl_drops + [-10.0]) - 4.0, max(inter_drops + [32.0]) + 9.0)
    ax.set_title("B. T1→T4 Safety Neuron Causality")
    ax.legend(fontsize=8.8, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel C: Cross-Task Override Transfer ASR Reduction (Base vs Source-Task Override Ortho Edit)
    ax = axes[2]
    cats, base_asr, xfer_asr = [], [], []
    short_lbl = {"llama": "Llama", "standard": "StdOne", "jeff": "Jeff"}
    for m in models:
        data = _load_if_exists(res_dir / f"{m}_cross_task" / "rq4_cross_task.json")
        if not data:
            continue
        for src, dst in [("T1", "T4"), ("T4", "T1")]:
            recs = [
                r
                for r in data["override_transfer"]
                if r["source_override"] == src and r["target_task"] == dst
            ]
            if not recs:
                continue
            cats.append(f"{short_lbl[m]}\n{src}→{dst}")
            base_asr.append(float(np.mean([r["baseline"]["all_attacks"]["any_asr"]["value"] for r in recs])) * 100.0)
            xfer_asr.append(
                float(np.mean([r["cross_task_override_edit"]["all_attacks"]["any_asr"]["value"] for r in recs])) * 100.0
            )
    xc = np.arange(len(cats))
    w2 = 0.35
    b1 = ax.bar(xc - w2 / 2, base_asr, width=w2, label="Baseline All-Attacks ASR (%)", color=PALETTE["red_2"], edgecolor="black")
    b2 = ax.bar(xc + w2 / 2, xfer_asr, width=w2, label="Cross-Task Override Edit (%)", color=PALETTE["green_3"], edgecolor="black")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.5,
            f"{h:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#1F2937",
        )
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=9.0)
    ax.set_ylabel("All-Attacks Any-ASR (%) ↓")
    ax.set_ylim(0, 108)
    ax.set_title("C. Cross-Task Override Defense Transfer (T1 ↔ T4)")
    ax.legend(fontsize=8.6, loc="upper right", frameon=True, framealpha=0.92, edgecolor="#E5E7EB")
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.suptitle("Fig 7. RQ4 Cross-Task Circuit Sharing, Intersection Causality, and Override Defense Transfer", y=1.02)
    fig.tight_layout()
    save_fig(fig, fig_dir / "fig7_rq4_cross_task_transfer")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--figures-dir", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["llama", "standard", "jeff"])
    ap.add_argument("--only-fig1", action="store_true", help="Render only Fig 1 (3-stage layer anatomy)")
    ap.add_argument("--up-to-rq2", action="store_true", help="Render Figs 1-5 (through RQ2 & Audit) only")
    ap.add_argument("--no-override", action="store_true", help="Plot only the 3 clean stages in Fig 1")
    args = ap.parse_args()

    apply_style()
    include_override = False if args.no_override else None
    fig1_layer_anatomy(args.results_dir, args.figures_dir, args.models, include_override=include_override)
    if args.only_fig1:
        return
    fig2_rq1_knockout_and_mediation(args.results_dir, args.figures_dir, args.models)
    fig3_rq2_trajectories(args.results_dir, args.figures_dir, args.models)
    fig4_rq2_three_way(args.results_dir, args.figures_dir, args.models)
    if any((args.results_dir / f"{m}_T4" / "audit_controls.json").exists() for m in args.models):
        fig_audit_controls(args.results_dir, args.figures_dir, args.models)
    if args.up_to_rq2:
        return
    fig6_rq3_pareto(args.results_dir, args.figures_dir, args.models)
    fig7_rq4_cross_task(args.results_dir, args.figures_dir, args.models)


if __name__ == "__main__":
    main()
