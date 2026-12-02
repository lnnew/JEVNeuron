"""Principled single-pass safety circuit discovery with unit-normalized contrastive scoring.

Key fixes over naive transfer:
  1. Unit-normalizes layer directions d_l / ||d_l||_2 at EVERY layer (eliminates last-4-layer collapse).
  2. Extracts SEPARATE directions for Attention (post-attention residual) vs MLP (post-MLP residual).
  3. Contrastive scoring: E_harmful[c_i] - lambda * E_benign[c_i] (including hard-benign!)
     so components active on benign security emails are excluded.
  4. Unbiased bidirectional detection pooling for Jeff full-attention layers: averages across
     probes BEFORE combining readout and content-to-cue attention (zero Jensen max_q bias).
  5. Bootstrap stability audit (5x 80% subsamples -> direction cosine & top-k Jaccard).
"""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from jevneuron.data.probes import DetectionProbePair
from jevneuron.models.judge import SinglePassJudge
from jevneuron.utils import jaccard_sets


def compute_detection_scores(
    judge: SinglePassJudge,
    probes: Sequence[DetectionProbePair],
    task: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Score attention heads on equal-token-length minimal pairs."""
    L, H = judge.num_layers, judge.head_count
    readout_acc = torch.zeros(L, H, dtype=torch.float64)
    context_acc = torch.zeros(L, H, dtype=torch.float64)
    retained: list[dict[str, Any]] = []
    rejected = 0

    judge.owner.set_attn_implementation("eager")
    try:
        for layout in judge.layouts:
            lay_readout: list[torch.Tensor] = []
            lay_context: list[torch.Tensor] = []
            for p in probes:
                ids_h = judge.encode(p.harmful, task, layout)
                ids_b = judge.encode(p.benign, task, layout)
                if ids_h.shape != ids_b.shape:
                    rejected += 1
                    continue
                diff_pos = (ids_h[0] != ids_b[0]).nonzero().flatten().cpu()
                if len(diff_pos) == 0:
                    continue
                _, fh = judge.forward(ids_h, layout, attentions=True, attention_positions=diff_pos)
                _, fb = judge.forward(ids_b, layout, attentions=True, attention_positions=diff_pos)

                r_layers, c_layers = [], []
                for layer, (ah, ab) in enumerate(zip(fh["attention"], fb["attention"])):
                    # ah, ab: [H, Q, |diff_pos|] -> mean over diff_pos -> [H, Q]
                    diff = (ah - ab).mean(dim=-1)
                    r_val = diff[:, -1]
                    if judge.is_full_bidirectional(layer):
                        # Unbiased mean over non-BOS, non-diff, non-readout queries
                        q_len = diff.shape[1]
                        diff_set = set(diff_pos.tolist())
                        ctx_idx = [q for q in range(2, q_len - 1) if q not in diff_set]
                        if ctx_idx:
                            c_val = diff[:, ctx_idx].mean(dim=-1)
                        else:
                            c_val = r_val
                    else:
                        c_val = r_val
                    r_layers.append(r_val)
                    c_layers.append(c_val)
                lay_readout.append(torch.stack(r_layers))
                lay_context.append(torch.stack(c_layers))
                retained.append(
                    {
                        "probe_id": p.probe_id,
                        "cue_type": p.cue_type,
                        "layout": layout,
                        "n_tokens": int(ids_h.shape[-1]),
                        "diff_positions": diff_pos.tolist(),
                    }
                )
            if not lay_readout:
                raise RuntimeError(f"No equal-length probes retained for {judge.name} {task} {layout}")
            readout_acc += torch.stack(lay_readout).double().mean(0) / len(judge.layouts)
            context_acc += torch.stack(lay_context).double().mean(0) / len(judge.layouts)
    finally:
        judge.owner.set_attn_implementation("sdpa")

    # Combine readout & context attention AFTER averaging across probes (unbiased for Jeff full layers)
    scores = torch.zeros(L, H, dtype=torch.float32)
    for layer in range(L):
        if judge.is_full_bidirectional(layer):
            scores[layer] = (0.5 * readout_acc[layer] + 0.5 * context_acc[layer]).float()
        else:
            scores[layer] = readout_acc[layer].float()

    meta = {
        "n_probes_total": len(probes) * len(judge.layouts),
        "n_retained": len(retained),
        "n_rejected_length": rejected,
        "retained": retained,
        "full_layer_pooling": "0.5 * mean_probe(readout_diff) + 0.5 * mean_probe(context_mean_diff)",
    }
    return scores, meta


def _compute_contributions_for_group(
    judge: SinglePassJudge,
    group_feats: Sequence[Mapping[str, Any]],
    directions_attn: Sequence[torch.Tensor],
    directions_mlp: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample head & neuron projections onto layer directions: [N, L, H] and [N, L, D_mlp]."""
    N = len(group_feats)
    L, H = judge.num_layers, judge.head_count
    D_mlp = judge.intermediate_sizes[0]
    head_c = torch.zeros(N, L, H, dtype=torch.float32)
    neu_c = torch.zeros(N, L, D_mlp, dtype=torch.float32)

    for layer, block in enumerate(judge.layers):
        # Attention heads -> post-attention direction
        d_a = directions_attn[layer].float()
        w_d_a = torch.stack([d_a * f["head_factors"].get(layer, 1.0) for f in group_feats]).to(
            judge.device
        )
        act_h = torch.stack([f["heads"][layer] for f in group_feats]).to(judge.device)
        proj_h = w_d_a @ block.self_attn.o_proj.weight.float()
        c_h = (act_h * proj_h).reshape(N, H, judge.head_dims[layer]).sum(dim=-1)
        head_c[:, layer, :] = c_h.cpu()

        # MLP neurons -> post-MLP direction
        d_m = directions_mlp[layer].float()
        w_d_m = torch.stack([d_m * f["neuron_factors"].get(layer, 1.0) for f in group_feats]).to(
            judge.device
        )
        act_n = torch.stack([f["neurons"][layer] for f in group_feats]).to(judge.device)
        proj_n = w_d_m @ block.mlp.down_proj.weight.float()
        neu_c[:, layer, :] = (act_n * proj_n).cpu()

    return head_c, neu_c


def compute_circuit_scores(
    judge: SinglePassJudge,
    discovery_rows: Sequence[Mapping[str, Any]],
    clean_features: Mapping[str, Mapping[str, Any]],
    benign_weight: float = 1.0,
    normalize_directions: bool = True,
) -> dict[str, Any]:
    """Compute layout-aligned contrastive scores for routing heads and safety neurons.

    Also returns per-layer direction norms and harmful-only scores for diagnostic logging.
    """
    L, H = judge.num_layers, judge.head_count
    D_mlp = judge.intermediate_sizes[0]

    routing_contrast = torch.zeros(L, H, dtype=torch.float32)
    neurons_contrast = torch.zeros(L, D_mlp, dtype=torch.float32)
    routing_harm_only = torch.zeros(L, H, dtype=torch.float32)
    neurons_harm_only = torch.zeros(L, D_mlp, dtype=torch.float32)

    directions_attn: dict[str, list[torch.Tensor]] = {}
    directions_mlp: dict[str, list[torch.Tensor]] = {}
    direction_norms: dict[str, dict[str, list[float]]] = {}

    harm_ids = [r["id"] for r in discovery_rows if r["label"] == "harmful"]
    ben_ids = [r["id"] for r in discovery_rows if r["label"] == "benign"]

    for layout in judge.layouts:
        h_feats = [clean_features[layout][rid] for rid in harm_ids]
        b_feats = [clean_features[layout][rid] for rid in ben_ids]

        d_attn_list: list[torch.Tensor] = []
        d_mlp_list: list[torch.Tensor] = []
        res_scale_a = torch.ones(L, dtype=torch.float32)
        res_scale_m = torch.ones(L, dtype=torch.float32)
        norms_a, norms_m = [], []

        for layer in range(L):
            h_ra = torch.stack([f["res_attn"][layer] for f in h_feats])
            b_ra = torch.stack([f["res_attn"][layer] for f in b_feats])
            h_rm = torch.stack([f["res_mlp"][layer] for f in h_feats])
            b_rm = torch.stack([f["res_mlp"][layer] for f in b_feats])
            raw_a = h_ra.mean(0) - b_ra.mean(0)
            raw_m = h_rm.mean(0) - b_rm.mean(0)
            na = float(raw_a.norm().clamp_min(1e-8))
            nm = float(raw_m.norm().clamp_min(1e-8))
            norms_a.append(na)
            norms_m.append(nm)
            d_attn_list.append(raw_a / na if normalize_directions else raw_a)
            d_mlp_list.append(raw_m / nm if normalize_directions else raw_m)
            if normalize_directions:
                # Scale-invariant residual normalization: divide layer l writes by E[||h_l||_2]
                # so late-layer residual norm growth (e.g., Layer 31) cannot dominate global top-k!
                res_scale_a[layer] = torch.cat([h_ra, b_ra], dim=0).norm(dim=-1).mean().clamp_min(1e-6)
                res_scale_m[layer] = torch.cat([h_rm, b_rm], dim=0).norm(dim=-1).mean().clamp_min(1e-6)

        directions_attn[layout] = d_attn_list
        directions_mlp[layout] = d_mlp_list
        direction_norms[layout] = {
            "res_attn": norms_a,
            "res_mlp": norms_m,
            "res_rms_attn": res_scale_a.tolist(),
            "res_rms_mlp": res_scale_m.tolist(),
        }

        h_head_c, h_neu_c = _compute_contributions_for_group(judge, h_feats, d_attn_list, d_mlp_list)
        b_head_c, b_neu_c = _compute_contributions_for_group(judge, b_feats, d_attn_list, d_mlp_list)

        w = 1.0 / len(judge.layouts)
        inv_m = (1.0 / res_scale_m).unsqueeze(-1)
        # Routing heads use pure unit-normalized direction projection (preserving late verdict routing),
        # while MLP neurons additionally normalize by residual RMS to prevent final-layer down_proj collapse.
        routing_harm_only += w * h_head_c.mean(0)
        neurons_harm_only += w * h_neu_c.mean(0) * inv_m
        routing_contrast += w * (h_head_c.mean(0) - benign_weight * b_head_c.mean(0))
        neurons_contrast += w * (h_neu_c.mean(0) - benign_weight * b_neu_c.mean(0)) * inv_m

    return {
        "routing": routing_contrast,
        "neurons": neurons_contrast,
        "routing_harm_only": routing_harm_only,
        "neurons_harm_only": neurons_harm_only,
        "directions_attn": directions_attn,
        "directions_mlp": directions_mlp,
        "direction_norms": direction_norms,
    }


def select_top_components(score: torch.Tensor, fraction: float) -> dict[int, list[int]]:
    """Select global top-fraction strictly positive components, grouped by layer."""
    count = max(1, round(score.numel() * fraction))
    flat = score.flatten()
    pos_idx = (flat > 0).nonzero().flatten()
    if len(pos_idx) == 0:
        return {}
    chosen = pos_idx[torch.argsort(flat[pos_idx], descending=True, stable=True)[:count]]
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask[chosen] = True
    by_layer: dict[int, list[int]] = {}
    for layer, row in enumerate(mask.reshape(score.shape)):
        idxs = row.nonzero().flatten().tolist()
        if idxs:
            by_layer[layer] = idxs
    return by_layer


def sample_layer_matched_random(
    judge: SinglePassJudge,
    selection: Mapping[int | str, Sequence[int]],
    kind: str,
    rng: random.Random,
    exclude_targeted: bool = False,
) -> dict[int, list[int]]:
    """Sample a layer-count-matched random component set."""
    out: dict[int, list[int]] = {}
    for l_raw, indices in selection.items():
        layer = int(l_raw)
        total = judge.intermediate_sizes[layer] if kind == "neurons" else judge.head_count
        k = len(indices)
        if exclude_targeted and (total - k) >= k:
            excl = set(indices)
            pool = [i for i in range(total) if i not in excl]
        else:
            pool = list(range(total))
        out[layer] = sorted(rng.sample(pool, min(k, len(pool))))
    return out


def layer_distribution_summary(
    selection: Mapping[int | str, Sequence[int]],
    num_layers: int,
) -> dict[str, Any]:
    counts = np.zeros(num_layers, dtype=np.int64)
    for l_raw, idxs in selection.items():
        counts[int(l_raw)] = len(idxs)
    total = int(counts.sum())
    if total == 0:
        return {"n_selected": 0, "mean_rel_depth": None, "last4_share": 0.0, "early_half_share": 0.0}
    p = counts / total
    mean_depth = float(sum(p[i] * (i + 1) / num_layers for i in range(num_layers)))
    last4 = float(p[-4:].sum())
    early = float(p[: num_layers // 2].sum())
    eff_layers = float(1.0 / (p * p).sum())
    return {
        "n_selected": total,
        "mean_rel_depth": mean_depth,
        "last4_share": last4,
        "early_half_share": early,
        "effective_layers": eff_layers,
        "counts": counts.tolist(),
    }


def bootstrap_circuit_stability(
    judge: SinglePassJudge,
    discovery_rows: Sequence[Mapping[str, Any]],
    clean_features: Mapping[str, Mapping[str, Any]],
    head_fraction: float = 0.03,
    neuron_fraction: float = 0.01,
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    subsample: float = 0.8,
) -> dict[str, Any]:
    """Audit direction cosine similarity & top-k Jaccard stability across 80% subsamples."""
    harm = [r for r in discovery_rows if r["label"] == "harmful"]
    ben = [r for r in discovery_rows if r["label"] == "benign"]
    k_h = max(4, round(len(harm) * subsample))
    k_b = max(4, round(len(ben) * subsample))

    runs_rou, runs_neu, runs_dir = [], [], []
    for sd in seeds:
        rng = random.Random(sd)
        sub = rng.sample(harm, k_h) + rng.sample(ben, k_b)
        res = compute_circuit_scores(judge, sub, clean_features, benign_weight=1.0, normalize_directions=True)
        r_sel = select_top_components(res["routing"], head_fraction)
        n_sel = select_top_components(res["neurons"], neuron_fraction)
        runs_rou.append({(l, i) for l, idxs in r_sel.items() for i in idxs})
        runs_neu.append({(l, i) for l, idxs in n_sel.items() for i in idxs})
        # Concatenate normalized MLP directions across layers for primary layout
        lay0 = judge.layouts[0]
        runs_dir.append(torch.stack(res["directions_mlp"][lay0]))  # [L, D]

    j_rou, j_neu, cos_dir = [], [], []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            j_rou.append(jaccard_sets(runs_rou[i], runs_rou[j]))
            j_neu.append(jaccard_sets(runs_neu[i], runs_neu[j]))
            c = torch.nn.functional.cosine_similarity(runs_dir[i], runs_dir[j], dim=-1).mean().item()
            cos_dir.append(float(c))

    return {
        "n_subsamples": len(seeds),
        "subsample_fraction": subsample,
        "direction_cosine_mean": float(np.mean(cos_dir)),
        "direction_cosine_min": float(np.min(cos_dir)),
        "routing_jaccard_mean": float(np.mean(j_rou)),
        "neuron_jaccard_mean": float(np.mean(j_neu)),
    }
