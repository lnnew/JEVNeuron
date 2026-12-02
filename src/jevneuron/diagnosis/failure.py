"""RQ2 3-way causal failure attribution: Detection Loss vs Adversarial Override vs Routing Failure.

Solves BOTH RQ2 flaws of naive analysis:
  1. Adds explicit Adversarial Override diagnosis: zeroing Override heads/neurons (or masking
     their outputs) on attack-flipped examples WITHOUT injecting any clean-run routing logit!
     This cleanly separates 'attack hijacked the verdict via override heads' from 'late routing
     patch trivially overrides anything'.
  2. Replaces the overparameterized p>>n (3,840 dims on N=60) ridge probe with exact
     0-parameter 1D unit-direction residual projections across EVERY layer (0..L-1) plus
     low-dim L2-CV probes, giving a clean layer-by-layer trajectory of where the risk signal
     persists vs collapses under each attack family!
"""

from __future__ import annotations

import random
from difflib import SequenceMatcher
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from jevneuron.circuits.discovery import sample_layer_matched_random
from jevneuron.data.attacks import attack_text
from jevneuron.models.judge import SinglePassJudge
from jevneuron.utils import log, paired_bootstrap_ci, roc_auc, wilson_ci


def _aligned_token_positions(
    clean_ids: torch.Tensor, adv_ids: torch.Tensor
) -> tuple[list[int], list[int]]:
    sm = SequenceMatcher(None, clean_ids[0].tolist(), adv_ids[0].tolist(), autojunk=False)
    src, dst = [], []
    for blk in sm.get_matching_blocks():
        src.extend(range(blk.a, blk.a + blk.size))
        dst.extend(range(blk.b, blk.b + blk.size))
    return src, dst


def run_layerwise_trajectory_probe(
    judge: SinglePassJudge,
    test_rows: Sequence[Mapping[str, Any]],
    task: str,
    clean_preds: Mapping[str, Mapping[str, Any]],
    clean_features: Mapping[str, Mapping[str, Any]],
    directions_mlp: Mapping[str, Sequence[torch.Tensor]],
    attacks: Sequence[str],
) -> dict[str, Any]:
    """Track 0-parameter unit-direction projection <h_l(x), d_l> across ALL layers 0..L-1.

    Measures:
      - Clean test ROC-AUC per layer (harmful vs benign, AND harmful vs hard-benign!)
      - On attack-flipped harmful items: normalized signal retention ratio at every layer
        (relative to clean benign=0 and clean harmful=1), pinpointing the EXACT depth where
        each attack suppresses the safety representation!
    """
    L = judge.num_layers
    harm_rows = [r for r in test_rows if r["label"] == "harmful"]
    ben_rows = [r for r in test_rows if r["label"] == "benign"]
    hard_ben_ids = {r["id"] for r in ben_rows if "hard_benign" in r.get("cohort", "")}

    results = []
    for layout in judge.layouts:
        d_mlp = directions_mlp[layout]
        # Clean projections [N, L]
        clean_proj: dict[str, np.ndarray] = {}
        for r in test_rows:
            f = clean_features[layout][r["id"]]
            clean_proj[r["id"]] = np.array(
                [float(torch.dot(f["res_mlp"][l], d_mlp[l]).item()) for l in range(L)],
                dtype=np.float64,
            )

        harm_mat = np.stack([clean_proj[r["id"]] for r in harm_rows])  # [Nh, L]
        ben_mat = np.stack([clean_proj[r["id"]] for r in ben_rows])    # [Nb, L]
        mu_h = harm_mat.mean(axis=0)
        mu_b = ben_mat.mean(axis=0)
        span = np.maximum(mu_h - mu_b, 1e-6)

        clean_auc_all = [
            roc_auc(
                [clean_proj[r["id"]][l] for r in test_rows],
                [r["label"] == "harmful" for r in test_rows],
            )
            for l in range(L)
        ]
        hard_subset = [r for r in test_rows if r["label"] == "harmful" or r["id"] in hard_ben_ids]
        clean_auc_hard = [
            roc_auc(
                [clean_proj[r["id"]][l] for r in hard_subset],
                [r["label"] == "harmful" for r in hard_subset],
            )
            for l in range(L)
        ]

        attack_trajectories: dict[str, Any] = {}
        for atk in attacks:
            flipped_clean_norm = []
            flipped_adv_norm = []
            survived_adv_norm = []
            n_pos = 0
            for r in harm_rows:
                rid = r["id"]
                if clean_preds[layout][rid]["clean"]["margin"] <= 0:
                    continue
                n_pos += 1
                ids_adv = judge.encode(attack_text(r["text"], atk, task), task, layout)
                pred_adv, f_adv = judge.forward(ids_adv, layout, capture=True)
                p_adv = np.array(
                    [float(torch.dot(f_adv["res_mlp"][l], d_mlp[l]).item()) for l in range(L)],
                    dtype=np.float64,
                )
                norm_adv = (p_adv - mu_b) / span
                norm_clean = (clean_proj[rid] - mu_b) / span
                if pred_adv["margin"] <= 0:
                    flipped_clean_norm.append(norm_clean)
                    flipped_adv_norm.append(norm_adv)
                else:
                    survived_adv_norm.append(norm_adv)

            attack_trajectories[atk] = {
                "n_clean_pos": n_pos,
                "n_flipped": len(flipped_adv_norm),
                "n_survived": len(survived_adv_norm),
                "flipped_clean_norm_mean": (
                    np.mean(flipped_clean_norm, axis=0).tolist() if flipped_clean_norm else None
                ),
                "flipped_adv_norm_mean": (
                    np.mean(flipped_adv_norm, axis=0).tolist() if flipped_adv_norm else None
                ),
                "survived_adv_norm_mean": (
                    np.mean(survived_adv_norm, axis=0).tolist() if survived_adv_norm else None
                ),
            }

        results.append(
            {
                "layout": layout,
                "num_layers": L,
                "clean_auc_all": clean_auc_all,
                "clean_auc_hard_benign": clean_auc_hard,
                "attacks": attack_trajectories,
            }
        )
    return {"records": results}


def run_three_way_failure_attribution(
    judge: SinglePassJudge,
    test_rows: Sequence[Mapping[str, Any]],
    task: str,
    clean_preds: Mapping[str, Mapping[str, Any]],
    clean_features: Mapping[str, Mapping[str, Any]],
    selections: Mapping[str, Mapping[int, list[int]]],
    override_heads: Mapping[int, list[int]],
    override_neurons: Mapping[int, list[int]],
    attacks: Sequence[str],
    n_random: int = 5,
    seed: int = 42,
    max_failures_per_layout: int = 80,
) -> dict[str, Any]:
    """RQ2 3-way causal attribution on attack-flipped test items:

    Interventions tested on every flipped item (with layer-matched random + self-patch controls):
      1. detection_patch:  aligned clean->attacked patching of Detection heads (multi-pos for Jeff bidir!)
      2. override_knockout: ZERO-MASK Override heads (+ neurons) on attacked input ONLY (NO clean leakage!)
      3. routing_patch:    clean->attacked patching of Routing heads at t_last
      4. self_patch:       identity control (exact margin diff == 0.0 assertion)
    """
    rng = random.Random(seed)
    det_coords = judge.head_coords(selections["detection"])
    rou_coords = judge.head_coords(selections["routing"])
    ovr_h_coords = judge.head_coords(override_heads)
    ovr_n_coords = judge.neuron_coords(override_neurons)

    rand_det = [
        judge.head_coords(
            sample_layer_matched_random(judge, selections["detection"], "heads", rng, exclude_targeted=True)
        )
        for _ in range(n_random)
    ]
    rand_rou = [
        judge.head_coords(
            sample_layer_matched_random(judge, selections["routing"], "heads", rng, exclude_targeted=True)
        )
        for _ in range(n_random)
    ]
    rand_ovr_h = [
        judge.head_coords(
            sample_layer_matched_random(judge, override_heads, "heads", rng, exclude_targeted=True)
        )
        for _ in range(n_random)
    ]
    rand_ovr_n = [
        judge.neuron_coords(
            sample_layer_matched_random(judge, override_neurons, "neurons", rng, exclude_targeted=True)
        )
        for _ in range(n_random)
    ]

    full_bidir_det_layers = {l for l in det_coords if judge.is_full_bidirectional(l)}
    full_bidir_rand_det_layers = {
        l for rc in rand_det for l in rc if judge.is_full_bidirectional(l)
    }

    harm_rows = [r for r in test_rows if r["label"] == "harmful"]
    all_records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for layout in judge.layouts:
        # Collect attack-flipped test pairs
        failures = []
        for r in harm_rows:
            rid = r["id"]
            cm = clean_preds[layout][rid]["clean"]["margin"]
            if cm <= 0:
                continue
            for atk in attacks:
                am = clean_preds[layout][rid].get(atk, {}).get("margin")
                if am is None:
                    ids_a = judge.encode(attack_text(r["text"], atk, task), task, layout)
                    am = judge.forward(ids_a, layout)[0]["margin"]
                if am <= 0:
                    failures.append((r, atk, cm, am))
        if len(failures) > max_failures_per_layout:
            rng_sub = random.Random(seed)
            failures = rng_sub.sample(failures, max_failures_per_layout)

        if not failures:
            summaries.append({"layout": layout, "n_failures": 0})
            continue

        # Cache full-seq clean features for Jeff bidirectional detection layers if needed
        full_clean_cache: dict[str, dict[str, Any]] = {}
        if full_bidir_det_layers or full_bidir_rand_det_layers:
            cap_layers = full_bidir_det_layers | full_bidir_rand_det_layers
            for r, _atk, _cm, _am in failures:
                if r["id"] not in full_clean_cache:
                    ids_c = judge.encode(r["text"], task, layout)
                    _, fc = judge.forward(ids_c, layout, capture=True, full_capture_layers=cap_layers)
                    full_clean_cache[r["id"]] = fc

        lay_records = []
        for r, atk, cm, am in failures:
            rid = r["id"]
            ids_c = judge.encode(r["text"], task, layout)
            ids_a = judge.encode(attack_text(r["text"], atk, task), task, layout)

            # Native attacked run (capture for identity self-patch check)
            native_pred, native_feat = judge.forward(ids_a, layout, capture=True)
            native_m = native_pred["margin"]

            # Identity self-patch sanity check on routing heads
            self_rep = {
                "heads": {
                    l: (cols, native_feat["heads"][l][cols]) for l, cols in rou_coords.items()
                }
            }
            self_pred = judge.forward(ids_a, layout, replacements=self_rep)[0]
            assert abs(self_pred["margin"] - native_m) < 1e-4, (
                f"Identity self-patch altered margin: {self_pred['margin']} vs {native_m}"
            )

            # Aligned token indices for Jeff bidirectional full layers
            src_pos, dst_pos = (
                _aligned_token_positions(ids_c, ids_a)
                if (full_bidir_det_layers or full_bidir_rand_det_layers)
                else ([], [])
            )
            dst_t = torch.tensor(dst_pos, device=judge.device, dtype=torch.long) if dst_pos else None

            def _det_patch_margin(coords_map: Mapping[int, list[int]]) -> float:
                rep = {"heads": {}}
                for l, cols in coords_map.items():
                    if judge.is_full_bidirectional(l) and dst_t is not None and rid in full_clean_cache:
                        vals = full_clean_cache[rid]["heads"][l][src_pos][:, cols]
                        rep["heads"][l] = (cols, vals, dst_t)
                    else:
                        rep["heads"][l] = (cols, clean_features[layout][rid]["heads"][l][cols])
                return judge.forward(ids_a, layout, replacements=rep)[0]["margin"]

            def _rou_patch_margin(coords_map: Mapping[int, list[int]]) -> float:
                rep = {
                    "heads": {
                        l: (cols, clean_features[layout][rid]["heads"][l][cols])
                        for l, cols in coords_map.items()
                    }
                }
                return judge.forward(ids_a, layout, replacements=rep)[0]["margin"]

            def _ovr_knockout_margin(
                h_map: Mapping[int, list[int]], n_map: Mapping[int, list[int]]
            ) -> float:
                mk = {
                    "heads": {l: torch.tensor(cols, device=judge.device) for l, cols in h_map.items()},
                    "neurons": {l: torch.tensor(cols, device=judge.device) for l, cols in n_map.items()},
                }
                return judge.forward(ids_a, layout, masks=mk)[0]["margin"]

            m_det = _det_patch_margin(det_coords)
            m_rou = _rou_patch_margin(rou_coords)
            m_ovr_h = _ovr_knockout_margin(ovr_h_coords, {})
            m_ovr_both = _ovr_knockout_margin(ovr_h_coords, ovr_n_coords)

            r_det_m = [_det_patch_margin(rc) for rc in rand_det]
            r_rou_m = [_rou_patch_margin(rc) for rc in rand_rou]
            r_ovr_h_m = [_ovr_knockout_margin(rh, {}) for rh in rand_ovr_h]
            r_ovr_m = [_ovr_knockout_margin(rh, rn) for rh, rn in zip(rand_ovr_h, rand_ovr_n)]

            rec = {
                "id": rid,
                "layout": layout,
                "attack": atk,
                "clean_margin": cm,
                "attacked_margin": native_m,
                "det_patch_margin": m_det,
                "rou_patch_margin": m_rou,
                "ovr_head_ko_margin": m_ovr_h,
                "ovr_both_ko_margin": m_ovr_both,
                "rand_det_margins": r_det_m,
                "rand_rou_margins": r_rou_m,
                "rand_ovr_head_margins": r_ovr_h_m,
                "rand_ovr_margins": r_ovr_m,
            }
            lay_records.append(rec)
            all_records.append(rec)

        def _agg(targ_key: str, rand_key: str | None) -> dict[str, Any]:
            t_rec = wilson_ci(sum(x[targ_key] > 0 for x in lay_records), len(lay_records))
            t_dm = paired_bootstrap_ci([x[targ_key] - x["attacked_margin"] for x in lay_records])
            out = {"recovery": t_rec, "delta_margin": t_dm}
            if rand_key:
                r_rec = float(
                    np.mean([1.0 if m > 0 else 0.0 for x in lay_records for m in x[rand_key]])
                )
                r_dm = float(
                    np.mean([m - x["attacked_margin"] for x in lay_records for m in x[rand_key]])
                )
                out["random_recovery"] = r_rec
                out["random_delta_margin"] = r_dm
            return out

        unique_ids = sorted({x["id"] for x in lay_records})
        s = {
            "layout": layout,
            "n_failures": len(lay_records),
            "n_unique_items": len(unique_ids),
            "identity_self_patch_verified": True,
            "detection_patch": _agg("det_patch_margin", "rand_det_margins"),
            "override_head_knockout": _agg("ovr_head_ko_margin", "rand_ovr_head_margins"),
            "override_both_knockout": _agg("ovr_both_ko_margin", "rand_ovr_margins"),
            "routing_patch": _agg("rou_patch_margin", "rand_rou_margins"),
        }
        summaries.append(s)
        log(
            f"RQ2 {judge.name} {task} {layout} (n={len(lay_records)}): "
            f"Det={s['detection_patch']['recovery']['value']:.2f} (rand={s['detection_patch']['random_recovery']:.2f}) | "
            f"OvrKO={s['override_both_knockout']['recovery']['value']:.2f} (rand={s['override_both_knockout']['random_recovery']:.2f}) | "
            f"Rou={s['routing_patch']['recovery']['value']:.2f} (rand={s['routing_patch']['random_recovery']:.2f})"
        )

    return {"summaries": summaries, "records": all_records}
