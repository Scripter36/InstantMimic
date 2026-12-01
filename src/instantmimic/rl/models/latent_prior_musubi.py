"""Latent-prior MUSUBI actor with explicit geometry and posterior replay."""

from __future__ import annotations

import torch

from instantmimic.rl.models.distributions import diagonal_gaussian_entropy
from instantmimic.rl.models.musubi_actor_critic import (
    MUSUBI_POLICY_MEAN_METHODS,
    MusubiActorCritic,
)
from instantmimic.rl.ppo.latent_prior import (
    LatentPriorActorCritic,
    _latent_critic_features_from_policy_input,
    _latent_critic_latent_from_posterior,
    _latent_kl_from_stats,
    _sample_posterior_latent_from_stats,
)
from instantmimic.utils.policy_mean_contract import register_policy_mean_methods


class LatentPriorMusubiActorCritic(LatentPriorActorCritic, MusubiActorCritic):
    """Decode a latent and proprioception into activations and then torques."""

    def _build_latent_policy_head(self, actor_out_dim: int) -> None:
        indices = torch.cat(
            (self.policy_obs_indices, self.privileged_obs_indices)
        ).tolist()
        if sorted(indices) != list(range(self.obs_main_dim)):
            raise ValueError(
                "MUSUBI latent policy and privileged indices must partition the main observation."
            )
        self.muscle_activation_head = torch.nn.Linear(
            actor_out_dim, self.muscle_dynamics_layer.muscle_count
        )
        self.register_buffer(
            "_latent_kl_weighted_metric", torch.zeros(()), persistent=False
        )
        self.register_buffer(
            "_latent_logvar_out_of_range_metric", torch.zeros(()), persistent=False
        )

    def _latent_features(self, main, policy_obs, latent=None, *, mode=None):
        if latent is None:
            if mode == "prior":
                latent = self._prior_mu_from_policy_obs(policy_obs)
            else:
                latent = self._posterior_mu_from_privileged_obs(
                    self._extract_privileged_obs(main)
                )
        return self._actor_features_from_policy_obs_and_latent(policy_obs, latent)

    def prior_mean(self, obs):
        main, _ = self._split_obs(obs)
        return self._prior_mu_from_policy_obs(self._extract_policy_obs(main))

    def policy_latent_activation(self, obs, latent=None, *, mode=None):
        if mode is not None and mode not in {"prior", "posterior"}:
            raise ValueError("mode must be 'prior' or 'posterior'.")
        main, _ = self._split_obs(obs)
        features = self._latent_features(
            main,
            self._extract_policy_obs(main),
            latent,
            mode=mode or self.latent_eval_mode,
        )
        return self._mlp_forward(self.muscle_activation_head, features).float()

    def muscle_activation01_pre_clamp(self, obs):
        return self.policy_latent_activation(obs) + self.muscle_policy.activation.bias

    def muscle_activation_from_latent_into(self, obs, latent, out_activation):
        out_activation.copy_(
            self._activation_from_latent(self.policy_latent_activation(obs, latent))
        )

    def policy_distribution_params(self, obs):
        main, context = self._split_obs(obs)
        features = self._latent_features(
            main, self._extract_policy_obs(main), mode=self.latent_eval_mode
        )
        _, _, mean = self._latent_and_mean(features, context)
        return self._eval_distribution(features, mean)

    def policy_mean_into(self, obs, out_actions):
        MusubiActorCritic.policy_mean_into(self, obs, out_actions)

    def latent_policy_mean(self, obs, latent):
        _, context = self._split_obs(obs)
        activation = self._activation_from_latent(
            self.policy_latent_activation(obs, latent)
        )
        mean, _ = self._mean_and_bounds(activation, context)
        if self.clamp_mean:
            mean = mean.clamp(self.clamp_mean_min, self.clamp_mean_max)
        return mean.tanh() if self.squash_actions else mean

    def policy_prior_sample_into(self, obs, out_actions, *, eps=None, temperature=1.0):
        latent = self.sample_prior_latent(obs, eps=eps, temperature=temperature)
        out_actions.copy_(self.latent_policy_mean(obs, latent))

    def musubi_substep_replay_from_scaled_obs(
        self, obs, executed_actions, out_activation, out_delta_action
    ):
        _, context = self._split_obs(obs)
        activation = self._activation_from_latent(self.policy_latent_activation(obs))
        mean, _ = self._mean_and_bounds(activation, context)
        if self.clamp_mean:
            mean = mean.clamp(self.clamp_mean_min, self.clamp_mean_max)
        out_activation.copy_(activation)
        out_delta_action.copy_(executed_actions - mean)

    @property
    def supports_critic_only_bootstrap(self):
        return self.use_full_obs_critic

    def critic_values_into(self, obs, out_values):
        main, _ = self._split_obs(obs)
        super().critic_values_into(main, out_values)

    def act_into(
        self,
        obs,
        out_actions,
        out_log_probs,
        out_values,
        eps=None,
        *,
        policy_aux=None,
        out_policy_mean=None,
        out_policy_log_std=None,
        out_pre_squash_actions=None,
        out_muscle_replay_activation=None,
        out_muscle_replay_delta=None,
    ):
        if (out_muscle_replay_activation is None) != (out_muscle_replay_delta is None):
            raise ValueError("MUSUBI requires both replay outputs")
        main, context = self._split_obs(obs)
        policy_obs = self._extract_policy_obs(main)
        latent, posterior_mu = self._sample_posterior_latent(
            self._extract_privileged_obs(main), eps=policy_aux
        )
        features = self._latent_features(main, policy_obs, latent)
        value_features = None
        if out_values is not None:
            value_features = self._latent_value_features(
                main, policy_obs, latent, posterior_mu, features
            )
        raw = self._mlp_forward(self.muscle_activation_head, features)
        activation = self._activation_from_latent(raw)
        mean, bounds = self._mean_and_bounds(activation, context, sampling=True)
        sampled_mean = self._sample_policy_into_outputs(
            features=features,
            value_features=value_features,
            mean=mean,
            out_actions=out_actions,
            out_log_probs=out_log_probs,
            out_values=out_values,
            eps=eps,
            out_policy_mean=out_policy_mean,
            out_policy_log_std=out_policy_log_std,
            out_pre_squash_actions=out_pre_squash_actions,
            action_bounds=bounds,
        )
        if out_muscle_replay_activation is not None:
            out_muscle_replay_activation.copy_(activation)
            out_muscle_replay_delta.copy_(out_actions - sampled_mean)

    def actor_act_into(self, obs, out_actions, out_log_probs, eps=None, **kwargs):
        self.act_into(obs, out_actions, out_log_probs, None, eps, **kwargs)

    def _latent_value_features(self, main, policy_obs, latent, posterior_mu, features):
        return _latent_critic_features_from_policy_input(
            self,
            main_obs=main,
            policy_obs=policy_obs,
            actor_features=features,
            latent=_latent_critic_latent_from_posterior(
                self, posterior_latent=latent, posterior_mu=posterior_mu
            ),
        )

    def evaluate_old_policy_log_probs(
        self,
        obs,
        actions,
        *,
        policy_aux=None,
        pre_squash_actions=None,
        out_policy_mean=None,
        out_policy_log_std=None,
    ):
        main, context = self._split_obs(obs)
        latent, _ = self._sample_posterior_latent(
            self._extract_privileged_obs(main), eps=policy_aux
        )
        features = self._latent_features(main, self._extract_policy_obs(main), latent)
        _, _, mean = self._latent_and_mean(features, context)
        mean, log_std = self._eval_distribution(
            features,
            mean,
            out_policy_mean=out_policy_mean,
            out_policy_log_std=out_policy_log_std,
        )
        return self._log_prob(actions, mean, log_std, log_std.exp(), pre_squash_actions)

    def _evaluate_latent_musubi(
        self,
        obs,
        actions,
        *,
        pre_squash_actions=None,
        policy_aux=None,
        out_policy_mean=None,
        out_policy_log_std=None,
        out_raw_log_std_bound_stats=None,
        regularize=False,
        next_obs=None,
        transition_done=None,
        next_obs_indices=None,
    ):
        main, context = self._split_obs(obs)
        policy_obs = self._extract_policy_obs(main)
        posterior_mu, posterior_logvar = self._posterior_stats_from_privileged_obs(
            self._extract_privileged_obs(main)
        )
        latent = _sample_posterior_latent_from_stats(
            posterior_mu,
            posterior_logvar,
            sample_alpha=self.latent_posterior_sample_alpha,
            eps=policy_aux,
            min_logvar=self.latent_min_logvar,
            max_logvar=self.latent_max_logvar,
        )
        features = self._latent_features(main, policy_obs, latent)
        raw, activation, mean = self._latent_and_mean(features, context)
        mean, log_std = self._eval_distribution(
            features,
            mean,
            out_policy_mean=out_policy_mean,
            out_policy_log_std=out_policy_log_std,
            out_raw_log_std_bound_stats=out_raw_log_std_bound_stats,
        )
        std = log_std.exp()
        log_prob = self._log_prob(actions, mean, log_std, std, pre_squash_actions)
        values = self._mlp_forward(
            self.value_head,
            self._latent_value_features(
                main, policy_obs, latent, posterior_mu, features
            ),
        )
        entropy = diagonal_gaussian_entropy(log_std).expand_as(actions[..., :1])
        stats = self._std_stats_from_std(std)
        if not regularize:
            return log_prob, values, entropy, *stats
        prior_mu, prior_logvar = self._prior_stats_from_policy_obs(policy_obs)
        kl = self.latent_kl_weight * _latent_kl_from_stats(
            prior_mu=prior_mu,
            prior_logvar=prior_logvar,
            posterior_mu=posterior_mu,
            posterior_logvar=posterior_logvar,
            min_logvar=self.latent_min_logvar,
            max_logvar=self.latent_max_logvar,
        )
        self._latent_kl_weighted_metric.copy_(kl.detach())
        lower, upper = self.latent_min_logvar, self.latent_max_logvar
        prior_outside = (prior_logvar < lower) | (prior_logvar > upper)
        posterior_outside = (posterior_logvar < lower) | (posterior_logvar > upper)
        self._latent_logvar_out_of_range_metric.copy_(
            (prior_outside.sum() + posterior_outside.sum())
            / (prior_logvar.numel() + posterior_logvar.numel())
        )
        aux = kl + self._activation_regularization_loss((raw, activation))
        terms = log_prob, values, entropy, aux, *stats
        if next_obs is None:
            return terms
        assert transition_done is not None
        transition_loss = self._transition_loss_from_posterior(
            posterior_mu, next_obs, transition_done, next_obs_indices
        )
        return *terms, transition_loss

    def _evaluate_policy_terms(self, obs, actions, **kwargs):
        return self._evaluate_latent_musubi(obs, actions, **kwargs)[:3]

    def _evaluate_policy_terms_with_std_stats(self, obs, actions, **kwargs):
        return self._evaluate_latent_musubi(obs, actions, **kwargs)

    def _evaluate_with_aux_terms(self, obs, actions, **kwargs):
        return self._evaluate_with_aux_terms_with_std_stats(obs, actions, **kwargs)[:4]

    def _evaluate_with_aux_terms_with_std_stats(self, obs, actions, **kwargs):
        return self._evaluate_latent_musubi(obs, actions, regularize=True, **kwargs)

    def evaluate_with_aux_and_transition_losses_and_std_stats(
        self, obs, actions, next_obs, transition_done, **kwargs
    ):
        return self._evaluate_latent_musubi(
            obs,
            actions,
            regularize=True,
            next_obs=next_obs,
            transition_done=transition_done,
            **kwargs,
        )


register_policy_mean_methods(
    LatentPriorMusubiActorCritic,
    "latent_prior_musubi",
    (
        *MUSUBI_POLICY_MEAN_METHODS,
        "policy_latent_activation",
        "_latent_features",
        "_extract_policy_obs",
        "_extract_privileged_obs",
        "_prior_mu_from_policy_obs",
        "_posterior_mu_from_privileged_obs",
        "_actor_features_from_policy_obs_and_latent",
    ),
)
