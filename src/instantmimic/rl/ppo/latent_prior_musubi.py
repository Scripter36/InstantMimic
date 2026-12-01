"""PPO hooks for MUSUBI's latent losses."""

from __future__ import annotations

import torch

from instantmimic.utils.network_precision import network_matmul_precision

from .agent import _UPDATE_EXTRA_METRIC_OFFSET, _UPDATE_SUMMARY_EXTRA_OFFSET
from .latent_prior import LatentPriorPPOAgent


class LatentPriorMusubiPPOAgent(LatentPriorPPOAgent):
    def _extra_update_metric_count(self) -> int:
        return super()._extra_update_metric_count() + 1

    def _extra_update_summary_keys(self) -> tuple[str, ...]:
        return (
            *super()._extra_update_summary_keys(),
            "latent_prior_logvar_out_of_range_fraction",
        )

    def _write_extra_update_summary_from_metrics(
        self, mean_metrics: torch.Tensor
    ) -> None:
        super()._write_extra_update_summary_from_metrics(mean_metrics)
        self._update_summary[_UPDATE_SUMMARY_EXTRA_OFFSET + 5].copy_(
            mean_metrics[_UPDATE_EXTRA_METRIC_OFFSET + 2]
        )

    def _compute_extra_update_metrics(
        self,
        *,
        batch_obs,
        batch_actions,
        policy_aux_loss,
        transition_aux_loss,
        batch_next_obs,
        batch_dones,
    ):
        return (
            self.network._latent_kl_weighted_metric,
            transition_aux_loss.float(),
            self.network._latent_logvar_out_of_range_metric,
        )

    @torch.no_grad()
    def muscle_activation_from_latent_into(self, obs, latent, out_activation):
        with network_matmul_precision():
            scaled_obs = self._scaled_eval_obs(obs)
            self.network.muscle_activation_from_latent_into(
                scaled_obs, latent.to(device=scaled_obs.device), out_activation
            )
