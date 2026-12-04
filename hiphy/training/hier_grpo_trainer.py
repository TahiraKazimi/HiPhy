"""
Hierarchical GRPO trainer — paper Eq. (7)–(8).
==============================================

`trl.GRPOTrainer` already supports per-stream normalization + batch-level
advantages via `multi_objective_aggregation="normalize_then_sum"`. The one
thing it cannot express with a fixed `reward_weights` vector is the paper's
per-prompt ``1/sqrt(n)`` rescaling of the summed *local* streams (n, the
number of physical principles, varies per prompt).

This subclass keeps **all** of TRL's generation / scoring / logging machinery
and overrides only the reward -> advantage computation so it matches the paper:

    A_hier^(i,j) = (R_hier^(i,j) - mu_i) / (sigma_i + eps)     # Eq. 7, per principle i
    A_global^(j) = (R_global^(j) - mu_g) / (sigma_g + eps)     # Eq. 7, global stream
                                                                #   (mu, sigma over the G rollouts of a prompt)
    A_sum^(j)    = A_global^(j) + (1/sqrt(n)) * sum_i A_hier^(i,j)   # Eq. 8
    A_hat^(j)    = (A_sum^(j) - mu_b) / (sigma_b + eps)              # Eq. 8, batch-level

Reward-function layout expected by this trainer (column order matters):

    reward_funcs[0]        -> global reward   R_global
    reward_funcs[1 .. K]   -> local per-principle rewards R_hier^(i)

Local slots that do not exist for a given prompt (fewer principles than slots)
must return ``float('nan')`` so they are excluded from the per-stream stats and
from the count ``n``. The global stream (column 0) must always be finite.
"""

from typing import Any

import torch
from trl import GRPOTrainer


def _nan_mean(x: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    return torch.nanmean(x, dim=dim, keepdim=keepdim)


def _nan_std(x: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """Population std ignoring NaNs (matches the per-group normalization in GRPO)."""
    mean = torch.nanmean(x, dim=dim, keepdim=True)
    var = torch.nanmean((x - mean) ** 2, dim=dim, keepdim=keepdim)
    return torch.sqrt(var)


def compute_hier_advantages(
    rewards_per_func: torch.Tensor,
    num_generations: int,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    Paper Eq. (7)-(8).

    Args:
        rewards_per_func: (N, K) tensor, N = num_prompts * num_generations,
            column 0 = global reward, columns 1..K-1 = per-principle local
            rewards (NaN for absent principle slots).
        num_generations: G, the group size (rollouts per prompt).

    Returns:
        (N,) advantage tensor A_hat, flattened in the same prompt-major order
        as `rewards_per_func`.
    """
    N, K = rewards_per_func.shape
    G = num_generations
    if G < 2 or N % G != 0 or K < 2:
        # No group to normalize over (e.g. eval) — advantages are unused there.
        return torch.zeros(N, device=rewards_per_func.device, dtype=torch.float32)

    P = N // G
    grouped = rewards_per_func.view(P, G, K).float()           # (P, G, K)

    # --- Eq. 7: normalize each stream across the G rollouts of its prompt ---
    mean_k = _nan_mean(grouped, dim=1, keepdim=True)           # (P, 1, K)
    std_k = _nan_std(grouped, dim=1, keepdim=True)             # (P, 1, K)
    A = (grouped - mean_k) / (std_k + eps)                     # (P, G, K), NaN kept for absent slots

    A_global = A[:, :, 0]                                      # (P, G)
    A_local = A[:, :, 1:]                                      # (P, G, L)

    # n = number of principles that actually exist for each prompt
    active = (~torch.isnan(grouped[:, :, 1:])).any(dim=1)      # (P, L)
    n = active.sum(dim=1).clamp(min=1).float()                 # (P,)

    # --- Eq. 8: global stream + (1/sqrt(n)) * sum of local streams ---
    local_sum = torch.nansum(A_local, dim=2)                  # (P, G), NaN treated as 0
    A_sum = A_global + local_sum / torch.sqrt(n).unsqueeze(1)  # (P, G)

    # --- Eq. 8: batch-level normalization ---
    flat = A_sum.reshape(-1)                                   # (N,)
    A_hat = (flat - flat.mean()) / (flat.std() + eps)
    return A_hat


class HierGRPOTrainer(GRPOTrainer):
    """GRPOTrainer whose advantages follow the HiPhy hierarchical objective."""

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        # Cache the gathered (full-batch) per-function rewards so we can
        # recompute advantages after the parent runs.
        rewards_per_func = super()._calculate_rewards(
            inputs, prompts, completions, completion_ids_list
        )
        self._cached_rewards_per_func = rewards_per_func
        return rewards_per_func

    def _generate_and_score_completions(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        self._cached_rewards_per_func = None
        output = super()._generate_and_score_completions(inputs)

        rpf = getattr(self, "_cached_rewards_per_func", None)
        if rpf is None:
            return output  # nothing to override (shouldn't happen in training)

        mode = "train" if self.model.training else "eval"
        num_generations = (
            self.num_generations if mode == "train"
            else getattr(self, "num_generations_eval", self.num_generations)
        )

        adv_full = compute_hier_advantages(rpf, num_generations).to(output["advantages"].device)

        # Slice back to this process's shard, exactly as the parent does.
        prompts = [x["prompt"] for x in inputs]
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        output["advantages"] = adv_full[process_slice].to(output["advantages"].dtype)
        return output
