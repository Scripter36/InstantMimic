import pytest
import torch
from muscle_warp_fixtures import make_context, make_muscle_spec

from instantmimic.muscle.runtime_specs import MuscleActorRuntimeSpec
from instantmimic.rl.models.latent_prior_musubi import LatentPriorMusubiActorCritic


def make_vae():
    spec = MuscleActorRuntimeSpec(make_muscle_spec(), 2)
    return LatentPriorMusubiActorCritic(
        obs_dim=4 + spec.layer.dimensions.obs_context_dim,
        act_dim=2,
        muscle_dynamics_spec=spec,
        activation_bound_loss_weight=1.0,
        layers=(8,),
        policy_obs_indices=[1, 3],
        privileged_obs_indices=[0, 2],
        latent_dim=2,
        posterior_hidden_dims=(8,),
        prior_hidden_dims=(8,),
        latent_kl_weight=0.01,
        latent_posterior_sample_alpha=1.0,
        latent_ar1_weight=0.1,
    )


def test_vae_replays_posterior_sample_and_backpropagates_kl_and_torque():
    torch.manual_seed(7)
    network = make_vae()
    with torch.no_grad():
        network.muscle_activation_head.bias.fill_(0.5)
    context = make_context(network.muscle_dynamics_layer)
    obs = torch.cat((torch.randn(context.shape[0], 4), context), dim=-1)
    policy_aux = torch.randn(obs.shape[0], 2)
    action = torch.empty((obs.shape[0], 2))
    log_prob = torch.empty((obs.shape[0], 1))
    value = torch.empty_like(log_prob)
    activation = torch.empty((obs.shape[0], 3))
    delta = torch.empty_like(action)
    with torch.no_grad():
        network.act_into(
            obs,
            action,
            log_prob,
            value,
            policy_aux=policy_aux,
            out_muscle_replay_activation=activation,
            out_muscle_replay_delta=delta,
        )
        torch.testing.assert_close(
            network.evaluate_old_policy_log_probs(obs, action, policy_aux=policy_aux),
            log_prob,
        )
        physical = network.muscle_dynamics_layer.torque_from_activation(
            activation, context, clamp_activation=False
        )
        torch.testing.assert_close(physical + delta, action)
    terms = network.evaluate_with_aux_and_transition_losses_and_std_stats(
        obs,
        action,
        obs.roll(1, 0),
        torch.zeros(obs.shape[0], dtype=torch.bool),
        policy_aux=policy_aux,
    )
    assert terms[2].shape == log_prob.shape
    assert terms[3] >= network.weighted_latent_kl_from_obs(obs) - 1e-6
    assert terms[-1] > 0
    (terms[0].mean() + terms[3] + terms[-1]).backward()
    for head in (
        network.muscle_activation_head,
        network.prior_mu_head,
        network.posterior_mu_head,
    ):
        assert head.weight.grad.abs().sum() > 0


def write_artifact(directory, config, payload):
    from omegaconf import OmegaConf

    from instantmimic.config.artifacts import build_checkpoint_metadata

    bundle = directory / "run_bundle/config/train_config_resolved.yaml"
    bundle.parent.mkdir(parents=True)
    OmegaConf.save(OmegaConf.create(config.to_dict()), bundle)
    path = directory / "checkpoints/agent.pt"
    path.parent.mkdir()
    torch.save({**payload, "_instantmimic": build_checkpoint_metadata()}, path)
    return path


def musubi_artifact_config(latent_dim=2):
    from test_latent_prior import artifact_config

    config = artifact_config(False)
    config["env"]["action"] = {"type": "musubi", "space": 2, "scale": 1.0}
    config["agent"]["latent_prior"]["latent_dim"] = latent_dim
    return config


def make_scaler(width):
    from instantmimic.rl.normalization import RunningStandardScaler

    scaler = RunningStandardScaler(width, device="cpu")
    scaler(torch.randn(8, width) + torch.arange(width), train=True)
    return scaler


def frozen_fixture(tmp_path, *, mutation=None):
    from instantmimic.config.loader import load_semantic_config

    network = make_vae()
    producer_names = [
        f"muscle_{index}" for index in range(network.muscle_dynamics_layer.muscle_count)
    ]
    env_state = {"musubi": {"identity": {"muscle_names": list(producer_names)}}}
    runtime_names = list(producer_names)
    scaler = make_scaler(network.obs_main_dim)
    state = network.state_dict()
    scaler_state = scaler.state_dict()
    spec = {
        "obs_main_dim": 4,
        "policy_obs_indices": [1, 3],
        "privileged_obs_indices": [0, 2],
    }
    if mutation == "policy_obs_indices":
        spec["policy_obs_indices"] = [3, 1]
    elif mutation == "privileged_obs_indices":
        spec["privileged_obs_indices"] = [2, 0]
    elif mutation == "scaler":
        scaler_state["running_variance"] = torch.ones(5)
    elif mutation == "prior":
        state["prior_trunk.0.weight"] = torch.zeros(8, 3)
    elif mutation == "actor":
        state["actor_trunk.0.weight"] = torch.zeros(8, 3)
    elif mutation == "action":
        runtime_names.append("extra_muscle")
    elif mutation == "muscle_order":
        runtime_names[0], runtime_names[1] = runtime_names[1], runtime_names[0]
    elif mutation == "muscle_names_missing":
        env_state = {}
    path = write_artifact(
        tmp_path,
        load_semantic_config(musubi_artifact_config()),
        {"network": state, "obs_scaler": scaler_state, "env_state": env_state},
    )
    return network, scaler, spec, runtime_names, path


def test_frozen_decoder_matches_vae_on_identical_observations(tmp_path):
    from instantmimic.inference.latent_musubi import FrozenLatentActivationAdapter

    network, scaler, spec, muscle_names, path = frozen_fixture(tmp_path)
    act_dim = len(muscle_names)
    adapter = FrozenLatentActivationAdapter.from_checkpoint(
        checkpoint_path=path,
        device="cpu",
        muscle_names=muscle_names,
        runtime_obs_spec=spec,
    )
    context = make_context(network.muscle_dynamics_layer)
    main = torch.randn(context.shape[0], network.obs_main_dim)
    obs = torch.cat((scaler(main), context), dim=-1)
    latent = torch.randn(context.shape[0], network.latent_dim)
    expected = torch.empty((context.shape[0], act_dim))
    network.muscle_activation_from_latent_into(obs, latent, expected)
    torch.testing.assert_close(adapter.prior_mean(main), network.prior_mean(obs))
    torch.testing.assert_close(adapter.policy_mean(main, latent), expected)
    assert all(not p.requires_grad for p in adapter.actor_trunk.parameters())


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("policy_obs_indices", "policy_obs_indices"),
        ("privileged_obs_indices", "privileged_obs_indices"),
        ("scaler", "observation scaler"),
        ("prior", "prior_trunk"),
        ("actor", "actor_trunk"),
        ("action", "muscle_activation_head"),
        (
            "muscle_order",
            r"muscle order differs at index 0: checkpoint='muscle_0', "
            r"runtime='muscle_1'",
        ),
        ("muscle_names_missing", "does not record the ordered MUSUBI muscle names"),
    ],
)
def test_frozen_decoder_rejects_incompatible_checkpoints(tmp_path, mutation, message):
    from instantmimic.inference.latent_musubi import FrozenLatentActivationAdapter

    _, _, spec, muscle_names, path = frozen_fixture(tmp_path, mutation=mutation)
    with pytest.raises(RuntimeError, match=message):
        FrozenLatentActivationAdapter.from_checkpoint(
            checkpoint_path=path,
            device="cpu",
            muscle_names=muscle_names,
            runtime_obs_spec=spec,
        )


@pytest.mark.parametrize(
    ("variant", "prior_mean"),
    [("frozen_latent", True), ("frozen_latent", False), ("end_to_end", None)],
)
def test_ostrich_command_uses_deployable_observations_and_reuses_decoder(
    tmp_path, variant, prior_mean
):
    from dataclasses import fields

    from freemusco_runtime_fixtures import build_freemusco_imitation_cfg

    from instantmimic.config.loader import load_semantic_config
    from instantmimic.envs.freemusco.tasks.freemusco_command_env import (
        FreemuscoCommandEnv,
    )
    from instantmimic.envs.freemusco.tasks.freemusco_command_env_cfg import (
        FreemuscoCommandEnvCfg,
    )
    from instantmimic.envs.freemusco.tasks.freemusco_imitation_env import (
        FreemuscoImitationEnv,
    )
    from instantmimic.rl.factory import (
        build_agent_from_semantic_config,
        resolve_agent_class_spec,
    )
    from instantmimic.rl.ppo.command_reuse_musubi import CommandReuseMusubiActorCritic
    from instantmimic.rl.runtime import (
        prepare_musubi_playback_payload,
        resolve_agent_runtime_spec,
    )
    from instantmimic.train.checkpointing import _load_agent_checkpoint

    base = build_freemusco_imitation_cfg(species="ostrich")
    base.action = {**base.action, "type": "musubi"}
    base.observations = {
        "previous_action": False,
        "applied_torque": False,
        "muscle_state": False,
        "phase": False,
    }
    producer = FreemuscoImitationEnv(base)
    try:
        producer_state = producer.get_control_runtime_spec()
        partition = producer.get_deployable_obs_spec()
        raw_obs, _ = producer.reset()
        network = LatentPriorMusubiActorCritic(
            obs_dim=raw_obs["policy"].shape[-1],
            act_dim=producer_state.policy_action_dim,
            muscle_dynamics_spec=producer_state.muscle_dynamics_spec,
            layers=[8],
            policy_obs_indices=partition["policy_obs_indices"],
            privileged_obs_indices=partition["privileged_obs_indices"],
            latent_dim=2,
            posterior_hidden_dims=[8],
            prior_hidden_dims=[8],
            latent_kl_weight=0.01,
        )
        scaler = make_scaler(network.obs_main_dim)
        source_path = write_artifact(
            tmp_path / "source",
            load_semantic_config(musubi_artifact_config()),
            {
                "network": network.state_dict(),
                "obs_scaler": scaler.state_dict(),
                "env_state": producer.get_checkpoint_state(),
            },
        )
    finally:
        producer.close()

    cfg = FreemuscoCommandEnvCfg(
        **{f.name: getattr(base, f.name) for f in fields(base) if f.init}
    )
    cfg.command_policy_mode = variant
    cfg.command_mode = "point_goal"
    cfg.low_level_checkpoint = str(source_path)
    if variant == "frozen_latent":
        cfg.action = {
            "type": "activation",
            "space": 120,
            "activation": {"function": "identity"},
        }
        cfg.observations = {
            **cfg.observations,
            "prior_mean": {} if prior_mean else False,
        }
    command = FreemuscoCommandEnv(cfg)
    try:
        observations, _ = command.reset()
        obs = observations["policy"]
        indices = partition["policy_obs_indices"]
        deployable_dim = len(indices)
        main = command._command_base_obs_buf[..., : network.obs_main_dim]
        torch.testing.assert_close(obs[..., :deployable_dim], main[..., indices])
        assert command._command_dim == 4
        scaled = torch.cat(
            (scaler(main), raw_obs["policy"][..., network.obs_main_dim :]), dim=-1
        )
        prior = network.prior_mean(scaled)
        spec = command.get_deployable_obs_spec()
        if variant == "frozen_latent":
            emitted = deployable_dim + 4 + (2 if prior_mean else 0)
            assert obs.shape[-1] == emitted
            assert spec["obs_main_dim"] == spec["policy_obs_dim"] == emitted
            assert spec["policy_obs_indices"] == list(range(emitted))
            assert spec["privileged_obs_indices"] == []
            if prior_mean:
                torch.testing.assert_close(obs[..., -2:], prior)
            assert command.get_control_runtime_spec().policy_action_dim == 2
            _, reward, *_ = command.step(torch.zeros((1, 2)))
            assert reward.isfinite().all()
            return

        assert spec["obs_main_dim"] == command._obs_main_dim == deployable_dim + 4
        assert spec["policy_obs_indices"] == list(range(deployable_dim + 4))
        values = musubi_artifact_config()
        values["env"]["command_policy_mode"] = variant
        values["agent"].pop("latent_prior")
        values["trainer"]["initialization"] = {
            "type": "policy_init",
            "checkpoint": str(source_path),
        }
        runtime_spec = resolve_agent_runtime_spec(command)

        def build(config):
            return build_agent_from_semantic_config(
                config,
                resolve_agent_class_spec(config),
                obs_dim=obs.shape[-1],
                act_dim=runtime_spec.policy_action_dim,
                num_envs=command.num_envs,
                device="cpu",
                runtime_spec=runtime_spec,
            )

        config = load_semantic_config(values)
        agent = build(config)
        assert isinstance(agent.network, CommandReuseMusubiActorCritic)
        critic = agent.network.value_head.weight.detach().clone()
        _load_agent_checkpoint(agent, source_path, checkpoint_load_mode="policy_init")
        torch.testing.assert_close(agent.network.value_head.weight, critic)
        raw_decoder = agent.network.muscle_activation01_pre_clamp(
            agent._scaled_eval_obs(obs)
        )
        torch.testing.assert_close(
            raw_decoder, network.policy_latent_activation(scaled, prior)
        )
        actions = agent.policy_mean(obs)
        prepare_musubi_playback_payload(agent, command, obs, actions)
        _, reward, *_ = command.step(actions)
        assert reward.isfinite().all()
        checkpoint = write_artifact(
            tmp_path / "command",
            config,
            {**agent.state_dict(), "env_state": command.get_checkpoint_state()},
        )
        values["trainer"]["initialization"] = {
            "type": "resume",
            "checkpoint": str(checkpoint),
        }
        resumed = build(load_semantic_config(values))
        resumed.load(checkpoint)
        torch.testing.assert_close(resumed.policy_mean(obs), agent.policy_mean(obs))
    finally:
        command.close()


@pytest.mark.parametrize("mode", ["direct", "end_to_end"])
def test_ostrich_command_rejects_prior_mean_without_frozen_decoder(mode):
    from dataclasses import fields

    from freemusco_runtime_fixtures import build_freemusco_imitation_cfg

    from instantmimic.envs.freemusco.tasks.freemusco_command_env import (
        FreemuscoCommandEnv,
    )
    from instantmimic.envs.freemusco.tasks.freemusco_command_env_cfg import (
        FreemuscoCommandEnvCfg,
    )

    base = build_freemusco_imitation_cfg(species="ostrich")
    cfg = FreemuscoCommandEnvCfg(
        **{f.name: getattr(base, f.name) for f in fields(base) if f.init}
    )
    cfg.command_policy_mode = mode
    cfg.observations = {**(cfg.observations or {}), "prior_mean": {}}
    with pytest.raises(ValueError, match="observations.prior_mean is unsupported"):
        FreemuscoCommandEnv(cfg)
