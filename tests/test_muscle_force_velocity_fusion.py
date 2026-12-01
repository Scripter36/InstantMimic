"""Compare fused force-velocity state and magnitude with the two-pass kernels."""

import numpy as np
import warp as wp

from instantmimic.muscle.muscle_qfrc_projector import (
    eval_muscle_force_magnitude_kernel,
    eval_muscle_force_velocity_magnitude_kernel,
    eval_muscle_force_velocity_state_kernel,
)


def test_force_velocity_magnitude_fusion_preserves_outputs_cpu() -> None:
    device = "cpu"
    # Include active clamp, shortening, lengthening, and passive-only output.
    waypoints = wp.array(
        np.array(
            [[[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]], [[0.0, 0.0, 0.0], [1.6, 0.0, 0.0]]],
            dtype=np.float32,
        ),
        dtype=wp.vec3,
        device=device,
    )
    geom = [
        waypoints,
        wp.array([0, 2], dtype=int, device=device),
        wp.array([[100.0, 1.0, 0.0, 0.1]], dtype=float, device=device),
    ]
    rest = wp.array([1.0], dtype=float, device=device)
    rest_scale = wp.array([2.0], dtype=float, device=device)
    activation = wp.array([[1.2], [0.4]], dtype=float, device=device)
    velocity = wp.array([[2.0], [-1.0]], dtype=float, device=device)
    moment = wp.array([[0.5], [0.6]], dtype=float, device=device)
    offsets = wp.array([0, 1], dtype=int, device=device)
    dofs = wp.array([0], dtype=int, device=device)
    active_model, passive_model = wp.vec3(0.0, 0.45, 0.0), wp.vec3(0.0, 4.0, 0.6)
    for include_active, include_passive in [(1.0, 1.0), (1.0, 0.25), (0.0, 1.0)]:
        common = [
            *geom,
            rest,
            rest_scale,
            activation,
            velocity,
            moment,
            offsets,
            dofs,
            0,
            1.2,
            0.2,
            1.8,
            2.0,
            1.5,
            1.0,
            include_active,
            active_model,
        ]
        original = [wp.empty((2, 1), dtype=float, device=device) for _ in range(6)]
        fused = [wp.empty((2, 1), dtype=float, device=device) for _ in range(6)]
        wp.launch(
            eval_muscle_force_velocity_state_kernel,
            (2, 1),
            inputs=common,
            outputs=original[:5],
            device=device,
        )
        wp.launch(
            eval_muscle_force_magnitude_kernel,
            (2, 1),
            inputs=[
                *geom,
                original[1],
                rest,
                1.2,
                0.2,
                1.8,
                0.0,
                include_active,
                include_passive,
                active_model,
                passive_model,
            ],
            outputs=[original[0], original[5]],
            device=device,
        )
        wp.launch(
            eval_muscle_force_velocity_magnitude_kernel,
            (2, 1),
            inputs=[*common, *fused[:5], include_passive, passive_model],
            outputs=[fused[5]],
            device=device,
        )
        for expected, actual in zip(original, fused, strict=True):
            exp, got = expected.numpy(), actual.numpy()
            assert np.isfinite(got).all()
            np.testing.assert_array_equal(exp.view(np.uint32), got.view(np.uint32))
        assert (fused[5].numpy() > 0).any()
        if not include_active:
            assert not fused[4].numpy().any()
