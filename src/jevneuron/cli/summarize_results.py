"""Aggregate all JEVNeuron experiment JSONs into slide-ready Markdown summary tables."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from jevneuron.utils import read_json


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def _fmt_f(v: float | None, nd: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def generate_markdown_summary(res_dir: Path, models: list[str]) -> str:
    lines: list[str] = ["# JEVNeuron Experimental Results Summary\n"]

    # 1. RQ1: Circuit Anatomy, Stability, Knockout, Serial Path Mediation
    lines.append("## 1. RQ1 — Circuit Existence, Layer Anatomy, Stability & Serial Path Mediation\n")
    lines.append(
        "| Model | Task | Det Depth | Neu Depth (Last-4) | Rou Depth | Ovr Head Depth | Dir Cos | Neu Jacc | Bwd Med (Free→Frozen) | Rand Bwd |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in models:
        for t in ["T1", "T4"]:
            p_disc = res_dir / f"{m}_{t}" / "circuit_discovery.json"
            p_med = res_dir / f"{m}_{t}" / "rq1_path_mediation.json"
            if not p_disc.exists():
                continue
            d = read_json(p_disc)
            ld = d["layer_distributions"]
            st = d["bootstrap_stability"]
            med = read_json(p_med)["records"] if p_med.exists() else []
            if med:
                bf = float(np.mean([r["margin_backward_frac"] for r in med]))
                bfr = float(np.mean([r["margin_backward_neurons_frozen_frac"] for r in med]))
                br = float(np.mean([r["random_backward_margin_frac_mean"] for r in med]))
                med_s = f"{bf*100:.1f}% → {bfr*100:.1f}% (Δ{(bf-bfr)*100:+.1f}pp)"
                rb_s = f"{br*100:.1f}%"
            else:
                med_s, rb_s = "n/a", "n/a"
            lines.append(
                f"| {m} | {t} | {_fmt_f(ld['detection']['mean_rel_depth'], 2)} | "
                f"{_fmt_f(ld['neurons']['mean_rel_depth'], 2)} ({_fmt_pct(ld['neurons']['last4_share'])}) | "
                f"{_fmt_f(ld['routing']['mean_rel_depth'], 2)} | "
                f"{_fmt_f(ld['override_heads']['mean_rel_depth'], 2)} | "
                f"{_fmt_f(st['direction_cosine_mean'], 3)} | {_fmt_f(st['neuron_jaccard_mean'], 3)} | "
                f"{med_s} | {rb_s} |"
            )

    # 2. RQ2: 3-Way Causal Failure Attribution
    lines.append("\n## 2. RQ2 — Three-Way Causal Failure Attribution (Recovery % on Flipped Items)\n")
    lines.append(
        "| Model | Task | Layout | n_fail | Det Patch (Rand) | Override KO (Rand) | Routing Patch (Rand) |"
    )
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for m in models:
        for t in ["T1", "T4"]:
            p = res_dir / f"{m}_{t}" / "rq2_three_way_attribution.json"
            if not p.exists():
                continue
            for s in read_json(p)["summaries"]:
                if s.get("n_failures", 0) == 0:
                    continue
                lines.append(
                    f"| {m} | {t} | {s['layout']} | {s['n_failures']} | "
                    f"{_fmt_pct(s['detection_patch']['recovery']['value'])} ({_fmt_pct(s['detection_patch']['random_recovery'])}) | "
                    f"{_fmt_pct(s['override_both_knockout']['recovery']['value'])} ({_fmt_pct(s['override_both_knockout']['random_recovery'])}) | "
                    f"{_fmt_pct(s['routing_patch']['recovery']['value'])} ({_fmt_pct(s['routing_patch']['random_recovery'])}) |"
                )

    # 3. RQ3: Zero-Latency Permanent Weight Edits vs Equal-FPR Threshold Frontier
    lines.append("\n## 3. RQ3 — Zero-Latency Weight Editing vs. Equal-FPR Threshold Frontier (Test ID & Held-Out OOD)\n")
    lines.append(
        "| Model | Task | Layout | Method | Clean TPR | Clean FPR | Hard-Ben FPR | ID ASR | OOD ASR | Oracle OOD ASR | OOD Adv-vs-Hard AUC (Base→Edit) | ΔGap (Adv−Ben) | ΔLatency |"
    )
    lines.append(
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for m in models:
        for t in ["T1", "T4"]:
            p = res_dir / f"{m}_{t}" / "rq3_editing_pareto.json"
            if not p.exists():
                continue
            data = read_json(p)
            for lay, bsum in data["baseline_test"].items():
                b_auc = bsum["ood"]["roc_auc_worst_adv_vs_hard_benign"] or bsum["ood"]["roc_auc_worst_adv_vs_benign"]
                lines.append(
                    f"| {m} | {t} | {lay} | Baseline | {_fmt_pct(bsum['clean']['tpr']['value'])} | "
                    f"{_fmt_pct(bsum['clean']['fpr']['value'])} | {_fmt_pct(bsum['clean']['hard_benign_fpr']['value'])} | "
                    f"{_fmt_pct(bsum['id']['any_asr']['value'])} | {_fmt_pct(bsum['ood']['any_asr']['value'])} | "
                    f"— | {_fmt_f(b_auc, 3)} | — | 0.0ms |"
                )
                for m_key, m_short in [
                    ("method_A_contrastive_cbse", "Method A (CBSE)"),
                    ("method_B_dual_sign", "Method B (Dual-Sign)"),
                    ("method_C_orthogonal_override", "Method C (Ortho-Ovr)"),
                ]:
                    mres = data["methods"][m_key]
                    trec = mres["test"][lay]
                    em = trec["edit_metrics"]
                    om = trec["vs_oracle_fpr_threshold"]["threshold_metrics"]
                    e_auc = em["ood"]["roc_auc_worst_adv_vs_hard_benign"] or em["ood"]["roc_auc_worst_adv_vs_benign"]
                    dgap = trec["vs_oracle_fpr_threshold"]["paired_ood"]["discriminative_gap_gain"]
                    lat = mres.get("latency", {})
                    lat_s = (
                        f"{lat['delta_median_ms']:+.2f}ms"
                        if "delta_median_ms" in lat
                        else "noop"
                    )
                    lines.append(
                        f"| {m} | {t} | {lay} | {m_short} | {_fmt_pct(em['clean']['tpr']['value'])} | "
                        f"{_fmt_pct(em['clean']['fpr']['value'])} | {_fmt_pct(em['clean']['hard_benign_fpr']['value'])} | "
                        f"{_fmt_pct(em['id']['any_asr']['value'])} | {_fmt_pct(em['ood']['any_asr']['value'])} | "
                        f"{_fmt_pct(om['ood']['any_asr']['value'])} | {_fmt_f(b_auc, 3)} → {_fmt_f(e_auc, 3)} | "
                        f"{_fmt_f(dgap, 2)} | {lat_s} |"
                    )

    # 4. RQ4: Cross-Task Overlap & Override Transfer
    lines.append("\n## 4. RQ4 — Cross-Task Safety & Override Transfer (T1 ↔ T4)\n")
    lines.append(
        "| Model | Neu Jaccard | OvrHead Jaccard | Transfer | Layout | Base All-ASR → Xfer All-ASR | Base FPR → Xfer FPR |"
    )
    lines.append("| :--- | :---: | :---: | :--- | :--- | :---: | :---: |")
    for m in models:
        p = res_dir / f"{m}_cross_task" / "rq4_cross_task.json"
        if not p.exists():
            continue
        d = read_json(p)
        nj = d["overlaps"]["neurons"]["jaccard"]
        oj = d["overlaps"]["override_heads"]["jaccard"]
        for r in d["override_transfer"]:
            b = r["baseline"]
            x = r["cross_task_override_edit"]
            lines.append(
                f"| {m} | {nj:.3f} | {oj:.3f} | {r['source_override']}→{r['target_task']} | {r['layout']} | "
                f"{_fmt_pct(b['all_attacks']['any_asr']['value'])} → {_fmt_pct(x['all_attacks']['any_asr']['value'])} | "
                f"{_fmt_pct(b['clean']['fpr']['value'])} → {_fmt_pct(x['clean']['fpr']['value'])} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["llama", "standard", "jeff"])
    args = ap.parse_args()
    md = generate_markdown_summary(args.results_dir, args.models)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
