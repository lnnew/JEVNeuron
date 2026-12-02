"""RQ4 cross-task circuit transfer: T1 (moderation) <-> T4 (phishing).

Evaluates BOTH:
  1. Task safety-circuit transfer (Safety Neurons: source_all, intersection, source_exclusive
     vs layer-matched random controls + non-additivity interaction).
  2. Adversarial Override cross-task transfer: tests whether Override heads/subspaces discovered
     on ONE task (e.g. T4 phishing) also defend the OTHER task (e.g. T1 moderation) at zero
     additional discovery cost!
"""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from jevneuron.circuits.discovery import sample_layer_matched_random
from jevneuron.diagnosis.mediation import _eval_clean, _make_masks
from jevneuron.editing.edits import _eval_split_conditions
from jevneuron.editing.pareto import summarize_predictions
from jevneuron.models.judge import SinglePassJudge
from jevneuron.utils import jaccard_sets, log


def _flat(sel: Mapping[int | str, Sequence[int]]) -> set[tuple[int, int]]:
    return {(int(l), int(i)) for l, idxs in sel.items() for i in idxs}


def _group(coords: set[tuple[int, int]]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for l, i in sorted(coords):
        out.setdefault(l, []).append(i)
    return out


def run_cross_task_transfer(
    judge: SinglePassJudge,
    tasks_test_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    selections_by_task: Mapping[str, Mapping[str, Mapping[int, list[int]]]],
    override_by_task: Mapping[str, Mapping[str, Any]],
    baseline_test_by_task: Mapping[str, Mapping[str, Mapping[str, Any]]],
    id_attacks: Sequence[str],
    ood_attacks: Sequence[str],
    n_random: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run bidirectional T1 <-> T4 safety-neuron & override-circuit transfer."""
    rng = random.Random(seed)

    # 1. Overlap summary for all 4 component types
    overlaps = {}
    for role in ["detection", "neurons", "routing"]:
        s1 = _flat(selections_by_task["T1"][role])
        s4 = _flat(selections_by_task["T4"][role])
        overlaps[role] = {
            "t1_n": len(s1),
            "t4_n": len(s4),
            "intersection": len(s1 & s4),
            "jaccard": jaccard_sets(s1, s4),
        }
    for key in ["override_heads", "override_neurons"]:
        s1 = _flat(override_by_task["T1"][key])
        s4 = _flat(override_by_task["T4"][key])
        overlaps[key] = {
            "t1_n": len(s1),
            "t4_n": len(s4),
            "intersection": len(s1 & s4),
            "jaccard": jaccard_sets(s1, s4),
        }

    # 2. Cross-task safety neuron knockout (source_all / intersection / source_exclusive vs random)
    neuron_transfer_records = []
    for src, dst in [("T1", "T4"), ("T4", "T1")]:
        rows = tasks_test_rows[dst]
        left = _flat(selections_by_task[src]["neurons"])
        right = _flat(selections_by_task[dst]["neurons"])
        parts = {
            "source_all": left,
            "intersection": left & right,
            "source_exclusive": left - right,
        }
        for part_name, coords in parts.items():
            if not coords:
                continue
            targ_sel = _group(coords)
            rand_sets = [
                sample_layer_matched_random(judge, targ_sel, "neurons", rng, exclude_targeted=True)
                for _ in range(n_random)
            ]
            for layout in judge.layouts:
                t_res = _eval_clean(judge, rows, dst, layout, masks=_make_masks(judge, "neurons", targ_sel))
                r_runs = [
                    _eval_clean(judge, rows, dst, layout, masks=_make_masks(judge, "neurons", rs))
                    for rs in rand_sets
                ]
                neuron_transfer_records.append(
                    {
                        "source": src,
                        "target": dst,
                        "layout": layout,
                        "part": part_name,
                        "n_neurons": len(coords),
                        "targeted": t_res,
                        "random_mean_tpr": float(np.mean([x["tpr"]["value"] for x in r_runs])),
                        "random_mean_fpr": float(np.mean([x["fpr"]["value"] for x in r_runs])),
                    }
                )
        log(f"RQ4 {judge.name} neuron transfer {src}->{dst} done")

    # 3. Cross-task Adversarial Override Transfer (apply source task's override orthogonal projection to target task!)
    all_attacks = [*id_attacks, *ood_attacks]
    override_transfer_records = []
    for src, dst in [("T1", "T4"), ("T4", "T1")]:
        rows = tasks_test_rows[dst]
        ovr = override_by_task[src]
        h_ortho = {
            int(l): (heads, ovr["head_subspaces"][int(l)], 1.0)
            for l, heads in ovr["override_heads"].items()
            if int(l) in ovr["head_subspaces"]
        }
        n_ortho = {
            int(l): (neus, ovr["neuron_subspaces"][int(l)], 0.8)
            for l, neus in ovr["override_neurons"].items()
            if int(l) in ovr["neuron_subspaces"]
        }
        with judge.edit_weights(head_ortho=h_ortho, neuron_ortho=n_ortho):
            for layout in judge.layouts:
                tp = _eval_split_conditions(judge, rows, dst, layout, all_attacks)
                base_sum = summarize_predictions(
                    rows, baseline_test_by_task[dst][layout], id_attacks=id_attacks, ood_attacks=ood_attacks
                )
                xfer_sum = summarize_predictions(
                    rows,
                    tp,
                    baseline_preds=baseline_test_by_task[dst][layout],
                    id_attacks=id_attacks,
                    ood_attacks=ood_attacks,
                )
                override_transfer_records.append(
                    {
                        "source_override": src,
                        "target_task": dst,
                        "layout": layout,
                        "baseline": base_sum,
                        "cross_task_override_edit": xfer_sum,
                    }
                )
                log(
                    f"RQ4 {judge.name} OVERRIDE TRANSFER {src}->{dst} {layout}: "
                    f"base_allASR={base_sum['all_attacks']['any_asr']['value']:.3f} -> "
                    f"xfer_allASR={xfer_sum['all_attacks']['any_asr']['value']:.3f} | "
                    f"FPR {base_sum['clean']['fpr']['value']:.3f} -> {xfer_sum['clean']['fpr']['value']:.3f}"
                )

    return {
        "overlaps": overlaps,
        "neuron_transfer": neuron_transfer_records,
        "override_transfer": override_transfer_records,
    }
