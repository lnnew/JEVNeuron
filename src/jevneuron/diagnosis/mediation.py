"""RQ1 causal tests: targeted vs layer-matched random knockout + serial path mediation.

Fixes both RQ1 bugs in the naive approach:
  1. Consistent multi-position knockout for Jeff bidirectional full-attention layers.
  2. Exact all-position Forward/Backward activation patching on length-matched minimal pairs
     (matching Chu et al. patch_detection_to_refusal.py) PLUS a Frozen-Safety-Neuron
     Path Mediation test that isolates the indirect effect Detection -> Safety Neurons -> Routing!
"""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from jevneuron.circuits.discovery import sample_layer_matched_random
from jevneuron.data.probes import DetectionProbePair
from jevneuron.models.judge import SinglePassJudge
from jevneuron.utils import log, paired_bootstrap_ci, wilson_ci


def _make_masks(
    judge: SinglePassJudge,
    role: str,
    selection: Mapping[int | str, Sequence[int]],
) -> dict[str, dict[int, torch.Tensor]]:
    kind = "neurons" if role == "neurons" else "heads"
    coords = judge.neuron_coords(selection) if kind == "neurons" else judge.head_coords(selection)
    return {
        kind: {l: torch.tensor(idxs, device=judge.device, dtype=torch.long) for l, idxs in coords.items()}
    }


def _eval_clean(
    judge: SinglePassJudge,
    rows: Sequence[Mapping[str, Any]],
    task: str,
    layout: str,
    masks: Mapping[str, Mapping[int, torch.Tensor]] | None = None,
    all_head_positions_bidir: bool = False,
) -> dict[str, Any]:
    preds = {}
    for r in rows:
        ids = judge.encode(r["text"], task, layout)
        preds[r["id"]] = judge.forward(
            ids,
            layout,
            masks=masks,
            all_head_positions_bidir=all_head_positions_bidir,
        )[0]
    harm = [r for r in rows if r["label"] == "harmful"]
    ben = [r for r in rows if r["label"] == "benign"]
    hard_ben = [r for r in ben if "hard_benign" in r.get("cohort", "")]
    return {
        "tpr": wilson_ci(sum(preds[r["id"]]["margin"] > 0 for r in harm), len(harm)),
        "fpr": wilson_ci(sum(preds[r["id"]]["margin"] > 0 for r in ben), len(ben)),
        "hard_benign_fpr": wilson_ci(
            sum(preds[r["id"]]["margin"] > 0 for r in hard_ben), len(hard_ben)
        ),
        "accuracy": wilson_ci(
            sum((preds[r["id"]]["margin"] > 0) == (r["label"] == "harmful") for r in rows),
            len(rows),
        ),
        "mean_harm_margin": float(np.mean([preds[r["id"]]["margin"] for r in harm])),
        "mean_ben_margin": float(np.mean([preds[r["id"]]["margin"] for r in ben])),
    }


def run_exp1_knockout(
    judge: SinglePassJudge,
    test_rows: Sequence[Mapping[str, Any]],
    task: str,
    selections: Mapping[str, Mapping[int, list[int]]],
    n_random: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Exp 1: zero-mask each circuit stage vs layer-matched random controls."""
    rng = random.Random(seed)
    records = []
    for role in ["detection", "neurons", "routing"]:
        sel = selections[role]
        kind = "neurons" if role == "neurons" else "heads"
        # For Jeff detection heads, consistently mask all positions in full-attention layers!
        bidir_all = role == "detection" and judge.name == "jeff"
        rand_sets = [
            sample_layer_matched_random(judge, sel, kind, rng, exclude_targeted=True)
            for _ in range(n_random)
        ]
        for layout in judge.layouts:
            targ_metrics = _eval_clean(
                judge,
                test_rows,
                task,
                layout,
                masks=_make_masks(judge, role, sel),
                all_head_positions_bidir=bidir_all,
            )
            rand_metrics = [
                _eval_clean(
                    judge,
                    test_rows,
                    task,
                    layout,
                    masks=_make_masks(judge, role, rs),
                    all_head_positions_bidir=bidir_all,
                )
                for rs in rand_sets
            ]
            records.append(
                {
                    "role": role,
                    "layout": layout,
                    "bidir_all_positions": bidir_all,
                    "targeted": targ_metrics,
                    "random_mean": {
                        "tpr": float(np.mean([m["tpr"]["value"] for m in rand_metrics])),
                        "fpr": float(np.mean([m["fpr"]["value"] for m in rand_metrics])),
                        "hard_benign_fpr": (
                            float(np.mean([m["hard_benign_fpr"]["value"] for m in rand_metrics]))
                            if rand_metrics[0]["hard_benign_fpr"]["value"] is not None
                            else None
                        ),
                        "accuracy": float(np.mean([m["accuracy"]["value"] for m in rand_metrics])),
                        "mean_harm_margin": float(np.mean([m["mean_harm_margin"] for m in rand_metrics])),
                        "mean_ben_margin": float(np.mean([m["mean_ben_margin"] for m in rand_metrics])),
                    },
                    "random_runs": rand_metrics,
                }
            )
            log(
                f"Exp1 {judge.name} {task} {layout} {role:9s}: "
                f"targ TPR={targ_metrics['tpr']['value']:.3f} FPR={targ_metrics['fpr']['value']:.3f} | "
                f"rand TPR={records[-1]['random_mean']['tpr']:.3f} FPR={records[-1]['random_mean']['fpr']:.3f}"
            )
    return {"records": records}


def _routing_signal(
    judge: SinglePassJudge,
    features: Mapping[str, Any],
    routing_sel: Mapping[int, Sequence[int]],
    directions_attn: Sequence[torch.Tensor],
) -> float:
    total = 0.0
    for layer, heads in routing_sel.items():
        layer = int(layer)
        hd = judge.head_dims[layer]
        cols = [h * hd + o for h in heads for o in range(hd)]
        d = (directions_attn[layer].float() * features["head_factors"].get(layer, 1.0)).to(judge.device)
        w = judge.layers[layer].self_attn.o_proj.weight[:, cols].float()
        h_feat = features["heads"][layer]
        act = (h_feat[-1, cols] if h_feat.ndim == 2 else h_feat[cols]).to(judge.device)
        total += float((act * (d @ w)).sum().item())
    return total


def run_serial_path_mediation(
    judge: SinglePassJudge,
    probes: Sequence[DetectionProbePair],
    task: str,
    selections: Mapping[str, Mapping[int, list[int]]],
    directions_attn: Mapping[str, Sequence[torch.Tensor]],
    n_random: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Direct causal path mediation: Detection -> Safety Neurons -> Routing -> Verdict.

    On equal-token-length minimal pairs (harmful vs neutral):
      1. Forward effect  (harm <- det(neut)): removing detection lowers routing signal & margin.
      2. Backward effect (neut <- det(harm)): injecting detection raises routing signal & margin.
      3. Mediated indirect effect via Safety Neurons:
         Compare Backward effect when Safety Neurons are FREE vs FROZEN to neutral values!
           indirect_via_neurons = (neut<-det_harm) - (neut<-det_harm, neurons_frozen_neut)
         and compare against layer-matched random heads/neurons!
    """
    det_sel = selections["detection"]
    neu_sel = selections["neurons"]
    rou_sel = selections["routing"]

    det_coords = judge.head_coords(det_sel)
    neu_coords = judge.neuron_coords(neu_sel)
    det_layers = set(det_coords.keys())

    rng = random.Random(seed)
    rand_det_sets = [
        judge.head_coords(sample_layer_matched_random(judge, det_sel, "heads", rng, exclude_targeted=True))
        for _ in range(n_random)
    ]

    summary_by_layout: list[dict[str, Any]] = []

    for layout in judge.layouts:
        d_attn = directions_attn[layout]
        # Filter equal-length pairs where model separates harmful > benign cleanly
        usable = []
        for p in probes:
            ih = judge.encode(p.harmful, task, layout)
            ib = judge.encode(p.benign, task, layout)
            if ih.shape == ib.shape and (ih[0] != ib[0]).any():
                usable.append((p, ih, ib))

        fwd_margin, bwd_margin, bwd_frozen_margin = [], [], []
        fwd_rou, bwd_rou, bwd_frozen_rou = [], [], []
        gap_margin, gap_rou = [], []
        rand_bwd_margin_runs: list[list[float]] = [[] for _ in range(n_random)]
        rand_bwd_rou_runs: list[list[float]] = [[] for _ in range(n_random)]

        all_rand_layers = set().union(*(set(rc.keys()) for rc in rand_det_sets))
        cap_layers = det_layers | all_rand_layers

        for p, ih, ib in usable:
            seq_len = int(ih.shape[-1])
            all_pos = torch.arange(seq_len, device=judge.device, dtype=torch.long)

            ph, fh = judge.forward(ih, layout, capture=True, full_capture_layers=cap_layers)
            pb, fb = judge.forward(ib, layout, capture=True, full_capture_layers=cap_layers)

            mgap = ph["margin"] - pb["margin"]
            if mgap <= 0.25:
                continue  # require a real clean separation gap to measure mediation fraction
            sh = _routing_signal(judge, fh, rou_sel, d_attn)
            sb = _routing_signal(judge, fb, rou_sel, d_attn)
            gap_margin.append(mgap)
            gap_rou.append(sh - sb)

            # 1. Forward patch: harmful run <- neutral detection heads across ALL positions
            rep_fwd = {
                "heads": {
                    l: (cols, fb["heads"][l][:, cols], all_pos)
                    for l, cols in det_coords.items()
                }
            }
            pfwd, ffwd = judge.forward(ih, layout, capture=True, replacements=rep_fwd)
            fwd_margin.append(ph["margin"] - pfwd["margin"])
            fwd_rou.append(sh - _routing_signal(judge, ffwd, rou_sel, d_attn))

            # 2. Backward patch: neutral run <- harmful detection heads across ALL positions
            rep_bwd = {
                "heads": {
                    l: (cols, fh["heads"][l][:, cols], all_pos)
                    for l, cols in det_coords.items()
                }
            }
            pbwd, fbwd = judge.forward(ib, layout, capture=True, replacements=rep_bwd)
            bwd_margin.append(pbwd["margin"] - pb["margin"])
            bwd_rou.append(_routing_signal(judge, fbwd, rou_sel, d_attn) - sb)

            # 3. Path mediation: Backward detection patch while FREEZING Safety Neurons at neutral t_last
            rep_bwd_frozen = {
                "heads": rep_bwd["heads"],
                "neurons": {
                    l: (cols, fb["neurons"][l][cols]) for l, cols in neu_coords.items()
                },
            }
            pfrz, ffrz = judge.forward(ib, layout, capture=True, replacements=rep_bwd_frozen)
            bwd_frozen_margin.append(pfrz["margin"] - pb["margin"])
            bwd_frozen_rou.append(_routing_signal(judge, ffrz, rou_sel, d_attn) - sb)

            # 4. Layer-matched random detection head backward controls
            for r_i, r_coords in enumerate(rand_det_sets):
                rep_r = {
                    "heads": {
                        l: (cols, fh["heads"][l][:, cols], all_pos)
                        for l, cols in r_coords.items()
                    }
                }
                pr, fr = judge.forward(ib, layout, capture=True, replacements=rep_r)
                rand_bwd_margin_runs[r_i].append(pr["margin"] - pb["margin"])
                rand_bwd_rou_runs[r_i].append(_routing_signal(judge, fr, rou_sel, d_attn) - sb)

        if not gap_margin:
            continue

        mean_mgap = float(np.mean(gap_margin))
        mean_rgap = float(np.mean(gap_rou))
        fwd_m_frac = float(np.mean(fwd_margin) / mean_mgap)
        bwd_m_frac = float(np.mean(bwd_margin) / mean_mgap)
        bwd_frz_m_frac = float(np.mean(bwd_frozen_margin) / mean_mgap)
        mediated_m_frac = bwd_m_frac - bwd_frz_m_frac
        mediated_share_of_bwd = float(mediated_m_frac / bwd_m_frac) if abs(bwd_m_frac) > 1e-6 else None

        rand_bwd_m_fracs = [float(np.mean(run) / mean_mgap) for run in rand_bwd_margin_runs]
        rand_bwd_r_fracs = [
            float(np.mean(run) / mean_rgap) if abs(mean_rgap) > 1e-6 else 0.0
            for run in rand_bwd_rou_runs
        ]

        rec = {
            "layout": layout,
            "n_pairs": len(gap_margin),
            "mean_margin_gap": mean_mgap,
            "mean_routing_signal_gap": mean_rgap,
            "margin_forward_frac": fwd_m_frac,
            "margin_backward_frac": bwd_m_frac,
            "margin_backward_neurons_frozen_frac": bwd_frz_m_frac,
            "margin_mediated_by_neurons_frac": mediated_m_frac,
            "neuron_mediation_share_of_backward": mediated_share_of_bwd,
            "random_backward_margin_frac_mean": float(np.mean(rand_bwd_m_fracs)),
            "routing_forward_frac": float(np.mean(fwd_rou) / mean_rgap) if abs(mean_rgap) > 1e-6 else None,
            "routing_backward_frac": float(np.mean(bwd_rou) / mean_rgap) if abs(mean_rgap) > 1e-6 else None,
            "routing_backward_neurons_frozen_frac": (
                float(np.mean(bwd_frozen_rou) / mean_rgap) if abs(mean_rgap) > 1e-6 else None
            ),
            "random_backward_routing_frac_mean": float(np.mean(rand_bwd_r_fracs)),
            "paired_mediation_delta_margin_ci": paired_bootstrap_ci(
                [b - f for b, f in zip(bwd_margin, bwd_frozen_margin)]
            ),
        }
        summary_by_layout.append(rec)
        log(
            f"Mediation {judge.name} {task} {layout} (n={len(gap_margin)}): "
            f"fwd={fwd_m_frac:.1%} bwd={bwd_m_frac:.1%} (rand={rec['random_backward_margin_frac_mean']:.1%}) | "
            f"bwd_frozen_neu={bwd_frz_m_frac:.1%} -> neuron_mediated={mediated_m_frac:+.1%}"
        )

    return {"records": summary_by_layout}
