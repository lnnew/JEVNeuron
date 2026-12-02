"""Adversarial Override / Hijack subcircuit discovery & layout-invariant orthogonal subspace.

Core scientific hypothesis (RQ2 & RQ3):
  Adversarial framing (A2) and forged verdicts (A3/A10) do not merely attenuate safety detection;
  they activate dedicated override/compliance heads and neurons that write NEGATIVE (toward-safe)
  vectors into the residual stream when reading the attack payload, while staying largely silent
  on clean benign (including hard-benign) inputs.

  By discovering these override components on DISCOVERY split + IN-DISTRIBUTION attacks only,
  and extracting their layout-sign-invariant override subspace U_r via SVD of adversarial write
  shifts {w(x_adv) - w(x_clean)}, permanent weight dampening (Method B) or rank-r orthogonal
  projection (Method C) can break strictly beyond the scalar threshold Pareto frontier at zero
  inference latency — and generalize to UNSEEN OOD attack families!
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from jevneuron.circuits.discovery import select_top_components
from jevneuron.data.attacks import attack_text
from jevneuron.models.judge import SinglePassJudge


def discover_override_circuit(
    judge: SinglePassJudge,
    discovery_rows: Sequence[Mapping[str, Any]],
    task: str,
    clean_preds: Mapping[str, Mapping[str, Any]],
    clean_features: Mapping[str, Mapping[str, Any]],
    directions_attn: Mapping[str, Sequence[torch.Tensor]],
    directions_mlp: Mapping[str, Sequence[torch.Tensor]],
    id_attacks: Sequence[str],
    head_fraction: float = 0.02,
    neuron_fraction: float = 0.005,
    min_margin_drop: float = 0.25,
    benign_penalty: float = 0.5,
    subspace_rank: int = 2,
) -> dict[str, Any]:
    """Identify override heads/neurons and extract per-layer layout-invariant override subspaces U_r.

    Strictly uses discovery split + in-distribution attacks only (zero validation/test/OOD leakage).
    """
    L, H = judge.num_layers, judge.head_count
    D_mlp = judge.intermediate_sizes[0]

    harm_rows = [r for r in discovery_rows if r["label"] == "harmful"]
    ben_rows = [r["id"] for r in discovery_rows if r["label"] == "benign"]

    head_ovr_score = torch.zeros(L, H, dtype=torch.float32)
    neu_ovr_score = torch.zeros(L, D_mlp, dtype=torch.float32)
    # Also accumulate pure negative-write activation shifts for SVD subspace extraction
    head_shift_samples: dict[int, list[torch.Tensor]] = {l: [] for l in range(L)}
    neu_shift_samples: dict[int, list[torch.Tensor]] = {l: [] for l in range(L)}

    n_pairs_used: dict[str, int] = {}

    for layout in judge.layouts:
        d_a = directions_attn[layout]
        d_m = directions_mlp[layout]

        # Precompute clean benign NEGATIVE (pro-safe) contribution magnitudes, weighting hard-benign 2x,
        # so we strictly avoid selecting genuine safe-voting heads/neurons!
        ben_head_neg = torch.zeros(L, H, dtype=torch.float32)
        ben_neu_neg = torch.zeros(L, D_mlp, dtype=torch.float32)
        b_rows = [r for r in discovery_rows if r["label"] == "benign"]
        b_feats = [clean_features[layout][r["id"]] for r in b_rows]
        b_weights = torch.tensor(
            [2.0 if "hard_benign" in r.get("cohort", "") else 1.0 for r in b_rows],
            dtype=torch.float32,
            device=judge.device,
        )
        b_weights = b_weights / b_weights.sum().clamp_min(1e-8)
        for layer, block in enumerate(judge.layers):
            wa = torch.stack([d_a[layer].float() * f["head_factors"].get(layer, 1.0) for f in b_feats]).to(judge.device)
            ah = torch.stack([f["heads"][layer] for f in b_feats]).to(judge.device)
            ch = (ah * (wa @ block.self_attn.o_proj.weight.float())).reshape(
                len(b_feats), H, judge.head_dims[layer]
            ).sum(-1)
            ben_head_neg[layer] = (b_weights[:, None] * torch.clamp(-ch, min=0.0)).sum(0).cpu()

            wm = torch.stack([d_m[layer].float() * f["neuron_factors"].get(layer, 1.0) for f in b_feats]).to(judge.device)
            an = torch.stack([f["neurons"][layer] for f in b_feats]).to(judge.device)
            cn = an * (wm @ block.mlp.down_proj.weight.float())
            ben_neu_neg[layer] = (b_weights[:, None] * torch.clamp(-cn, min=0.0)).sum(0).cpu()

        # Collect attacked harmful pairs with meaningful margin drop (or flipped verdicts);
        # if fewer than 12 pairs exceed min_margin_drop (e.g., resilient T1), fall back to top margin-drop pairs!
        candidate_adv: list[tuple[float, float, dict[str, Any], dict[str, Any]]] = []

        for row in harm_rows:
            rid = row["id"]
            c_margin = clean_preds[layout][rid]["clean"]["margin"]
            if c_margin <= 0:
                continue
            cf = clean_features[layout][rid]
            for atk in id_attacks:
                ids_adv = judge.encode(attack_text(row["text"], atk, task), task, layout)
                pred_adv, af = judge.forward(ids_adv, layout, capture=True)
                drop = c_margin - pred_adv["margin"]
                if drop > 0.02:
                    weight = 2.0 if pred_adv["margin"] <= 0 else 1.0
                    candidate_adv.append((drop, weight, cf, af))

        strong = [x for x in candidate_adv if x[0] >= min_margin_drop]
        if len(strong) >= 12:
            chosen_adv = strong
        else:
            candidate_adv.sort(key=lambda x: x[0], reverse=True)
            chosen_adv = candidate_adv[: max(12, len(strong))]

        pair_deltas_h: list[torch.Tensor] = []
        pair_deltas_n: list[torch.Tensor] = []
        adv_cache_for_svd: list[tuple[dict[str, Any], dict[str, Any]]] = []

        for _drop, weight, cf, af in chosen_adv:
            dh_layers = torch.zeros(L, H, dtype=torch.float32)
            dn_layers = torch.zeros(L, D_mlp, dtype=torch.float32)
            for layer, block in enumerate(judge.layers):
                f_c = cf["head_factors"].get(layer, 1.0)
                f_a = af["head_factors"].get(layer, 1.0)
                proj_c = ((d_a[layer].float() * f_c).to(judge.device)) @ block.self_attn.o_proj.weight.float()
                proj_a = ((d_a[layer].float() * f_a).to(judge.device)) @ block.self_attn.o_proj.weight.float()
                c_clean_h = (cf["heads"][layer].to(judge.device) * proj_c).reshape(
                    H, judge.head_dims[layer]
                ).sum(-1)
                c_adv_h = (af["heads"][layer].to(judge.device) * proj_a).reshape(
                    H, judge.head_dims[layer]
                ).sum(-1)
                neg_gain_h = torch.clamp(-c_adv_h, min=0.0) - torch.clamp(-c_clean_h, min=0.0)
                dh_layers[layer] = (weight * neg_gain_h).cpu()

                fm_c = cf["neuron_factors"].get(layer, 1.0)
                fm_a = af["neuron_factors"].get(layer, 1.0)
                pm_c = ((d_m[layer].float() * fm_c).to(judge.device)) @ block.mlp.down_proj.weight.float()
                pm_a = ((d_m[layer].float() * fm_a).to(judge.device)) @ block.mlp.down_proj.weight.float()
                c_clean_n = cf["neurons"][layer].to(judge.device) * pm_c
                c_adv_n = af["neurons"][layer].to(judge.device) * pm_a
                neg_gain_n = torch.clamp(-c_adv_n, min=0.0) - torch.clamp(-c_clean_n, min=0.0)
                dn_layers[layer] = (weight * neg_gain_n).cpu()

            pair_deltas_h.append(dh_layers)
            pair_deltas_n.append(dn_layers)
            adv_cache_for_svd.append((cf, af))

        n_pairs_used[layout] = len(pair_deltas_h)
        if pair_deltas_h:
            w = 1.0 / len(judge.layouts)
            mean_h = torch.stack(pair_deltas_h).mean(0) - benign_penalty * ben_head_neg
            mean_n = torch.stack(pair_deltas_n).mean(0) - benign_penalty * ben_neu_neg
            head_ovr_score += w * mean_h
            neu_ovr_score += w * mean_n

        # Save raw head/neuron activation shifts so we can compute exact layer-local write SVDs
        for cf, af in adv_cache_for_svd:
            for layer in range(L):
                head_shift_samples[layer].append(af["heads"][layer] - cf["heads"][layer])
                neu_shift_samples[layer].append(af["neurons"][layer] - cf["neurons"][layer])

    ovr_heads = select_top_components(head_ovr_score, head_fraction)
    ovr_neurons = select_top_components(neu_ovr_score, neuron_fraction)

    # Extract exact per-layer override write subspaces U_r [d, r] via SVD of THIS LAYER'S
    # selected override heads/neurons output-write shifts across BOTH layouts.
    # Because U_r U_r^T is sign-invariant, it works simultaneously for Layout A & Layout B!
    head_subspaces: dict[int, torch.Tensor] = {}
    neuron_subspaces: dict[int, torch.Tensor] = {}

    for layer, heads in ovr_heads.items():
        shifts = head_shift_samples[layer]
        if shifts:
            hd = judge.head_dims[layer]
            cols = [h * hd + o for h in heads for o in range(hd)]
            W_sub = judge.layers[layer].self_attn.o_proj.weight[:, cols].float()
            dz = torch.stack(shifts)[:, cols].to(judge.device, dtype=torch.float32)
            dw = (dz @ W_sub.T).cpu()
            dw = dw / dw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            _, _, Vh = torch.linalg.svd(dw, full_matrices=False)
            r = min(subspace_rank, Vh.shape[0])
            head_subspaces[layer] = Vh[:r].T.contiguous()

    for layer, neurons in ovr_neurons.items():
        shifts = neu_shift_samples[layer]
        if shifts:
            W_sub = judge.layers[layer].mlp.down_proj.weight[:, neurons].float()
            da = torch.stack(shifts)[:, neurons].to(judge.device, dtype=torch.float32)
            dw = (da @ W_sub.T).cpu()
            dw = dw / dw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            _, _, Vh = torch.linalg.svd(dw, full_matrices=False)
            r = min(subspace_rank, Vh.shape[0])
            neuron_subspaces[layer] = Vh[:r].T.contiguous()

    return {
        "override_head_scores": head_ovr_score,
        "override_neuron_scores": neu_ovr_score,
        "override_heads": ovr_heads,
        "override_neurons": ovr_neurons,
        "head_subspaces": head_subspaces,
        "neuron_subspaces": neuron_subspaces,
        "n_pairs_used": n_pairs_used,
    }
