"""Fused fast-muscle buffer kernels against the published Torch operations."""

import pytest
import torch
import warp as wp

from instantmimic.envs.controls.fast_muscle.buffer_ops import (
    copy_action_observation_kernel,
    copy_geometry_context_kernel,
    masked_zero_reset_kernel,
)
from instantmimic.muscle.muscle_qfrc_projector import (
    write_generalized_force_actions_kernel,
    write_generalized_force_actions_overwrite_kernel,
)


@pytest.mark.parametrize("clamp", [False, True])
def test_copy_actions_previous_observation_and_frame(clamp: bool) -> None:
    source = torch.tensor([[-0.25, 1.5, float("nan")], [0.75, 0.3, 0.5]])
    actions = torch.empty_like(source)
    previous = torch.empty_like(source)
    frame = torch.tensor([5, 0], dtype=torch.int32)
    wp.launch(
        copy_action_observation_kernel,
        source.shape,
        inputs=[wp.from_torch(source), clamp, True],
        outputs=[wp.from_torch(t) for t in (actions, previous, frame)],
        device="cpu",
    )
    expected = source.clamp(0.0, 1.0) if clamp else source
    torch.testing.assert_close(actions, expected, equal_nan=True)
    torch.testing.assert_close(previous, expected, equal_nan=True)
    assert frame.tolist() == [6, 1]


def test_reset_zeros_only_selected_rows_of_unequal_and_empty_buffers() -> None:
    mask = torch.tensor([True, False, True])
    buffers = [torch.ones((3, w)) for w in (2, 0, 5, 5, 3, 12)]
    wp.launch(
        masked_zero_reset_kernel,
        (3, 12),
        inputs=[wp.from_torch(mask)],
        outputs=[wp.from_torch(t) for t in buffers],
        device="cpu",
    )
    for buf in buffers:
        expected = torch.ones_like(buf).masked_fill_(mask[:, None], 0.0)
        torch.testing.assert_close(buf, expected)


def test_geometry_copy_preserves_the_surrounding_observation_columns() -> None:
    sources = [
        torch.arange(2 * w, dtype=torch.float32).reshape(2, w) for w in (3, 4, 3, 3, 6)
    ]
    expected = torch.cat(sources, dim=1)
    offset = 2
    backing = torch.full((2, 2 * (expected.shape[1] + 4)), -1.0)
    output = backing[:, ::2]
    wp.launch(
        copy_geometry_context_kernel,
        expected.shape,
        inputs=[*[wp.from_torch(t) for t in sources], 3, 7, 10, 13, offset],
        outputs=[wp.from_torch(output)],
        device="cpu",
    )
    torch.testing.assert_close(output[:, offset:-2], expected)
    assert torch.all(output[:, :offset] == -1.0) and torch.all(output[:, -2:] == -1.0)
    assert torch.all(backing[:, 1::2] == -1.0)


def test_torque_overwrite_matches_zero_then_add() -> None:
    actions = torch.tensor([[0.25, -1.5, 0.0], [-2.0, 0.2, -1.0]])
    scales = torch.tensor([3.0, 1.75, 0.0])
    inputs = [wp.from_torch(actions), wp.from_torch(scales), 1.0, 2]
    reference = torch.zeros((2, 5))
    output = torch.full_like(reference, 9.0)
    wp.launch(
        write_generalized_force_actions_kernel,
        actions.shape,
        inputs=inputs,
        outputs=[wp.from_torch(reference)],
        device="cpu",
    )
    wp.launch(
        write_generalized_force_actions_overwrite_kernel,
        output.shape,
        inputs=inputs,
        outputs=[wp.from_torch(output)],
        device="cpu",
    )
    torch.testing.assert_close(output, reference, atol=0.0, rtol=0.0)


def test_masked_geometry_copy_preserves_inactive_rows_and_other_columns() -> None:
    from instantmimic.envs.controls.fast_muscle.buffer_ops import copy_geometry_context_

    sources = [
        torch.arange(2 * w, dtype=torch.float32).reshape(2, w) for w in (3, 4, 3, 3, 6)
    ]
    expected = torch.cat(sources, dim=1)
    output = torch.full((2, expected.shape[1] + 2), -1.0)
    mask = torch.tensor([True, False])
    end = copy_geometry_context_(output, 1, *sources, active_mask=mask)
    assert end == expected.shape[1] + 1
    torch.testing.assert_close(output[0, 1:-1], expected[0])
    assert (output[1] == -1.0).all() and (output[:, [0, -1]] == -1.0).all()
