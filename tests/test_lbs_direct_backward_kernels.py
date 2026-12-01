"""The four direct-start LBS backward kernels against a float64 reference.

The kernels differ in attachment arity (one or two bodies per waypoint) and
in root selection (one static root, or ``body_rootid``); both start-index
conventions are covered.
"""

from __future__ import annotations

import pytest
import torch
import warp as wp

from instantmimic.muscle.muscle_dynamics_kernels import (
    make_accumulate_lbs_activation_grad_fixed1_direct_muscle_from_body_adjoint_kernel,
    make_accumulate_lbs_activation_grad_fixed1_direct_muscle_from_body_adjoint_multi_root_kernel,
    make_accumulate_lbs_activation_grad_fixed1_direct_start_from_body_adjoint_kernel,
    make_accumulate_lbs_activation_grad_fixed1_direct_start_from_body_adjoint_multi_root_kernel,
    make_accumulate_lbs_activation_grad_fixed2_direct_muscle_from_body_adjoint_kernel,
    make_accumulate_lbs_activation_grad_fixed2_direct_muscle_from_body_adjoint_multi_root_kernel,
    make_accumulate_lbs_activation_grad_fixed2_direct_start_from_body_adjoint_kernel,
    make_accumulate_lbs_activation_grad_fixed2_direct_start_from_body_adjoint_multi_root_kernel,
)
from instantmimic.muscle.reference.quaternion import quat_rotate

_ENVS, _BODIES, _MUSCLES = 2, 4, 2
# Muscle 0 has waypoints 0-2 (two segments), muscle 1 has waypoints 3-5.
_SEGMENT_MUSCLE = [0, 0, 1, 1]
_SEGMENT_START = [0, 1, 3, 4]


def _inputs(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    waypoints = 6
    quat = randn(_ENVS, _BODIES, 4)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    local0, local1 = randn(waypoints, 3), randn(waypoints, 3)
    weight0 = torch.rand(waypoints, generator=generator, dtype=torch.float64)
    return {
        "body_pos": randn(_ENVS, _BODIES, 3),
        "quat": quat,
        "subtree_com": randn(_ENVS, _BODIES, 3),
        "unit_force": torch.rand(
            (_ENVS, _MUSCLES), generator=generator, dtype=torch.float64
        )
        + 0.5,
        "body_rootid": torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        "linear_adjoint": randn(_ENVS, _BODIES, 3),
        "angular_adjoint": randn(_ENVS, _BODIES, 3),
        "body2": torch.randint(
            0, _BODIES, (waypoints, 2), generator=generator, dtype=torch.int32
        ),
        "local_weight0": torch.cat((local0, weight0[:, None]), dim=1),
        "local_weight1": torch.cat((local1, 1.0 - weight0[:, None]), dim=1),
    }


def _reference(inputs: dict[str, torch.Tensor], arity: int, root) -> torch.Tensor:
    grad = torch.zeros((_ENVS, _MUSCLES), dtype=torch.float64)
    local_weights = (inputs["local_weight0"], inputs["local_weight1"])[:arity]
    for env in range(_ENVS):
        for muscle, start in zip(_SEGMENT_MUSCLE, _SEGMENT_START, strict=True):
            attachments = []
            blended = []
            for waypoint, sign in ((start, 1.0), (start + 1, -1.0)):
                total = torch.zeros(3, dtype=torch.float64)
                for slot, local_weight in enumerate(local_weights):
                    body = int(inputs["body2"][waypoint, slot])
                    point = inputs["body_pos"][env, body] + quat_rotate(
                        inputs["quat"][env, body], local_weight[waypoint, :3]
                    )
                    weight = local_weight[waypoint, 3]
                    total = total + weight * point
                    attachments.append((body, point, weight, sign))
                blended.append(total)
            segment = blended[1] - blended[0]
            force = inputs["unit_force"][env, muscle] * segment / segment.norm()
            for body, point, weight, sign in attachments:
                lever = point - inputs["subtree_com"][env, root(body)]
                term = inputs["linear_adjoint"][env, body] + torch.cross(
                    inputs["angular_adjoint"][env, body], lever, dim=0
                )
                grad[env, muscle] += sign * weight * (term @ force)
    return grad


@pytest.mark.parametrize("arity", [1, 2])
@pytest.mark.parametrize("multi_root", [False, True])
@pytest.mark.parametrize("segment_plus_muscle", [False, True])
def test_direct_start_backward_matches_the_reference(
    arity: int, multi_root: bool, segment_plus_muscle: bool
) -> None:
    wp.init()
    inputs = _inputs(seed=3 + arity + 2 * multi_root)
    root_body = 1
    if multi_root:
        expected = _reference(
            inputs, arity, lambda body: int(inputs["body_rootid"][body])
        )
    else:
        expected = _reference(inputs, arity, lambda body: root_body)

    def array(name: str, dtype: object) -> wp.array:
        value = inputs[name]
        if value.dtype == torch.float64:
            value = value.float()
        return wp.from_torch(value.contiguous(), dtype=dtype)

    factories = {
        (
            1,
            False,
        ): make_accumulate_lbs_activation_grad_fixed1_direct_start_from_body_adjoint_kernel,
        (
            2,
            False,
        ): make_accumulate_lbs_activation_grad_fixed2_direct_start_from_body_adjoint_kernel,
        (
            1,
            True,
        ): make_accumulate_lbs_activation_grad_fixed1_direct_start_from_body_adjoint_multi_root_kernel,
        (
            2,
            True,
        ): make_accumulate_lbs_activation_grad_fixed2_direct_start_from_body_adjoint_multi_root_kernel,
    }
    factory = factories[(arity, multi_root)]
    kernel = (
        factory(segment_plus_muscle)
        if multi_root
        else factory(root_body, segment_plus_muscle)
    )
    leading = [
        array("body_pos", wp.vec3),
        array("quat", wp.quat),
        array("subtree_com", wp.vec3),
        array("unit_force", wp.float32),
    ]
    if multi_root:
        leading.append(array("body_rootid", wp.int32))
    # The segment-plus-muscle convention derives the start waypoint from the
    # segment and muscle indices and ignores the table.
    start = [0] * len(_SEGMENT_START) if segment_plus_muscle else _SEGMENT_START
    attachments = [array("body2", wp.vec2i), array("local_weight0", wp.vec4)]
    if arity == 2:
        attachments.append(array("local_weight1", wp.vec4))
    grad = torch.zeros((_ENVS, _MUSCLES))
    wp.launch(
        kernel,
        dim=(_ENVS, len(_SEGMENT_MUSCLE)),
        inputs=[
            *leading,
            array("linear_adjoint", wp.float32),
            array("angular_adjoint", wp.float32),
            wp.from_torch(torch.tensor(_SEGMENT_MUSCLE, dtype=torch.int32)),
            wp.from_torch(torch.tensor(start, dtype=torch.int32)),
            *attachments,
        ],
        outputs=[wp.from_torch(grad)],
        device="cpu",
    )
    assert float(expected.abs().max()) > 0.1
    torch.testing.assert_close(grad.double(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("arity", [1, 2])
@pytest.mark.parametrize("multi_root", [False, True])
@pytest.mark.parametrize("segment_plus_muscle", [False, True])
def test_direct_muscle_backward_matches_the_reference(
    arity: int, multi_root: bool, segment_plus_muscle: bool
) -> None:
    wp.init()
    inputs = _inputs(seed=3 + arity + 2 * multi_root)
    root_body = 1
    if multi_root:
        expected = _reference(
            inputs, arity, lambda body: int(inputs["body_rootid"][body])
        )
    else:
        expected = _reference(inputs, arity, lambda body: root_body)

    def array(name: str, dtype: object) -> wp.array:
        value = inputs[name]
        if value.dtype == torch.float64:
            value = value.float()
        return wp.from_torch(value.contiguous(), dtype=dtype)

    factories = {
        (
            1,
            False,
        ): make_accumulate_lbs_activation_grad_fixed1_direct_muscle_from_body_adjoint_kernel,
        (
            2,
            False,
        ): make_accumulate_lbs_activation_grad_fixed2_direct_muscle_from_body_adjoint_kernel,
        (
            1,
            True,
        ): make_accumulate_lbs_activation_grad_fixed1_direct_muscle_from_body_adjoint_multi_root_kernel,
        (
            2,
            True,
        ): make_accumulate_lbs_activation_grad_fixed2_direct_muscle_from_body_adjoint_multi_root_kernel,
    }
    factory = factories[(arity, multi_root)]
    kernel = (
        factory(segment_plus_muscle)
        if multi_root
        else factory(root_body, segment_plus_muscle)
    )
    leading = [
        array("body_pos", wp.vec3),
        array("quat", wp.quat),
        array("subtree_com", wp.vec3),
        array("unit_force", wp.float32),
    ]
    if multi_root:
        leading.append(array("body_rootid", wp.int32))
    start = [0] * len(_SEGMENT_START) if segment_plus_muscle else _SEGMENT_START
    muscle_offsets = torch.tensor([0, 2, 4], dtype=torch.int32)
    attachments = [array("body2", wp.vec2i), array("local_weight0", wp.vec4)]
    if arity == 2:
        attachments.append(array("local_weight1", wp.vec4))
    # Fill with sentinel to prove zeroing grad_activation beforehand is unnecessary.
    grad = torch.full((_ENVS, _MUSCLES), 999.0, dtype=torch.float32)
    wp.launch(
        kernel,
        dim=(_ENVS, _MUSCLES),
        inputs=[
            *leading,
            array("linear_adjoint", wp.float32),
            array("angular_adjoint", wp.float32),
            wp.from_torch(muscle_offsets),
            wp.from_torch(torch.tensor(start, dtype=torch.int32)),
            *attachments,
        ],
        outputs=[wp.from_torch(grad)],
        device="cpu",
    )
    assert float(expected.abs().max()) > 0.1
    torch.testing.assert_close(grad.double(), expected, rtol=1e-4, atol=1e-4)
