"""Native device operations for persistent controller buffers."""

from typing import Any

import torch
import warp as wp

from instantmimic.utils.torch_warp_capture import warp_stream_from_torch


def _wp_stream(tensor: torch.Tensor):
    if not tensor.is_cuda:
        return None
    return warp_stream_from_torch(torch.cuda.current_stream(tensor.device))


@wp.kernel
def copy_2d_kernel(source: wp.array2d(dtype=Any), target: wp.array2d(dtype=Any)):
    i, j = wp.tid()
    target[i, j] = type(target[i, j])(source[i, j])


@wp.kernel
def masked_zero_2d_kernel(values: wp.array2d(dtype=Any), mask: wp.array(dtype=wp.bool)):
    i, j = wp.tid()
    if mask[i]:
        values[i, j] = type(values[i, j])(0)


def copy_2d_(target: torch.Tensor, source: torch.Tensor) -> None:
    if target.shape != source.shape or target.ndim != 2:
        raise ValueError("Controller copy requires matching two-dimensional buffers")
    if not target.is_cuda:
        target.copy_(source)
        return
    if target.numel():
        wp.launch(
            copy_2d_kernel,
            dim=tuple(target.shape),
            inputs=[wp.from_torch(source), wp.from_torch(target)],
            device=str(target.device),
            stream=_wp_stream(target),
        )


def masked_zero_2d_(values: torch.Tensor, mask: torch.Tensor) -> None:
    if not values.is_cuda:
        values.masked_fill_(mask.unsqueeze(-1), 0.0)
        return
    if values.numel():
        wp.launch(
            masked_zero_2d_kernel,
            dim=tuple(values.shape),
            inputs=[wp.from_torch(values), wp.from_torch(mask)],
            device=str(values.device),
            stream=_wp_stream(values),
        )


@wp.kernel(enable_backward=False)
def copy_geometry_context_kernel(
    xpos: wp.array2d(dtype=wp.float32),
    xquat: wp.array2d(dtype=wp.float32),
    xipos: wp.array2d(dtype=wp.float32),
    subtree_com: wp.array2d(dtype=wp.float32),
    cdof: wp.array2d(dtype=wp.float32),
    w0: int,
    w1: int,
    w2: int,
    w3: int,
    offset: int,
    target: wp.array2d(dtype=wp.float32),
):
    env_idx, col = wp.tid()
    if col < w0:
        val = xpos[env_idx, col]
    elif col < w1:
        val = xquat[env_idx, col - w0]
    elif col < w2:
        val = xipos[env_idx, col - w1]
    elif col < w3:
        val = subtree_com[env_idx, col - w2]
    else:
        val = cdof[env_idx, col - w3]
    target[env_idx, offset + col] = val


@wp.kernel(enable_backward=False)
def copy_geometry_context_masked_kernel(
    active_mask: wp.array(dtype=wp.bool),
    xpos: wp.array2d(dtype=wp.float32),
    xquat: wp.array2d(dtype=wp.float32),
    xipos: wp.array2d(dtype=wp.float32),
    subtree_com: wp.array2d(dtype=wp.float32),
    cdof: wp.array2d(dtype=wp.float32),
    w0: int,
    w1: int,
    w2: int,
    w3: int,
    offset: int,
    target: wp.array2d(dtype=wp.float32),
):
    env_idx, col = wp.tid()
    if not active_mask[env_idx]:
        return
    if col < w0:
        val = xpos[env_idx, col]
    elif col < w1:
        val = xquat[env_idx, col - w0]
    elif col < w2:
        val = xipos[env_idx, col - w1]
    elif col < w3:
        val = subtree_com[env_idx, col - w2]
    else:
        val = cdof[env_idx, col - w3]
    target[env_idx, offset + col] = val


def copy_geometry_context_(
    target: torch.Tensor,
    offset: int,
    xpos: torch.Tensor,
    xquat: torch.Tensor,
    xipos: torch.Tensor,
    subtree_com: torch.Tensor,
    cdof: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
) -> int:
    w0 = int(xpos.shape[1])
    w1 = w0 + int(xquat.shape[1])
    w2 = w1 + int(xipos.shape[1])
    w3 = w2 + int(subtree_com.shape[1])
    total = w3 + int(cdof.shape[1])
    sources = (xpos, xquat, xipos, subtree_com, cdof)
    if active_mask is not None and (
        active_mask.shape != (target.shape[0],)
        or active_mask.dtype != torch.bool
        or active_mask.device != target.device
    ):
        raise ValueError(
            "Geometry context mask must be boolean with one value per environment"
        )
    if (
        not target.is_cuda
        or offset < 0
        or target.dtype != torch.float32
        or any(
            src.device != target.device or src.dtype != torch.float32 for src in sources
        )
    ):
        cur = int(offset)
        for src in sources:
            w = int(src.shape[1])
            destination = target.narrow(1, cur, w)
            if active_mask is None:
                copy_2d_(destination, src)
            else:
                torch.where(active_mask[:, None], src, destination, out=destination)
            cur += w
        return cur
    if any(src.shape[0] != target.shape[0] for src in sources):
        raise ValueError("Geometry context buffers must have matching batch sizes")
    if offset + total > target.shape[1]:
        raise ValueError("Geometry context exceeds the destination width")
    if total == 0 or target.shape[0] == 0:
        return int(offset) + total
    kernel = copy_geometry_context_kernel
    inputs = []
    if active_mask is not None:
        kernel = copy_geometry_context_masked_kernel
        inputs.append(wp.from_torch(active_mask, dtype=wp.bool))
    wp.launch(
        kernel,
        dim=(int(target.shape[0]), total),
        inputs=[
            *inputs,
            wp.from_torch(xpos, dtype=wp.float32),
            wp.from_torch(xquat, dtype=wp.float32),
            wp.from_torch(xipos, dtype=wp.float32),
            wp.from_torch(subtree_com, dtype=wp.float32),
            wp.from_torch(cdof, dtype=wp.float32),
            w0,
            w1,
            w2,
            w3,
            int(offset),
        ],
        outputs=[wp.from_torch(target, dtype=wp.float32)],
        device=str(target.device),
        stream=_wp_stream(target),
    )
    return int(offset) + total


def zero_(values: torch.Tensor) -> None:
    if not values.is_cuda:
        values.zero_()
        return
    if values.numel():
        wp.from_torch(values).zero_()


@wp.kernel(enable_backward=False)
def copy_action_observation_kernel(
    source: wp.array2d[float],
    clamp_activation: bool,
    increment_frame: bool,
    actions: wp.array2d[float],
    observation: wp.array2d[float],
    frame: wp.array[int],
):
    env, col = wp.tid()
    value = source[env, col]
    if clamp_activation and not wp.isnan(value):
        value = wp.clamp(value, 0.0, 1.0)
    actions[env, col] = value
    observation[env, col] = value
    if increment_frame and col == 0:
        frame[env] += 1


def copy_action_observation_(
    source: torch.Tensor,
    actions: torch.Tensor,
    observation: torch.Tensor,
    *,
    clamp_activation: bool,
    frame: torch.Tensor | None,
) -> None:
    fuse_frame = (
        frame is not None
        and frame.device == actions.device
        and frame.dtype == torch.int32
        and frame.shape == (actions.shape[0],)
    )
    if (
        source.is_cuda
        and source.ndim == 2
        and source.numel()
        and all(
            t.device == source.device
            and t.dtype == torch.float32
            and t.shape == source.shape
            for t in (source, actions, observation)
        )
    ):
        wp.launch(
            copy_action_observation_kernel,
            dim=tuple(source.shape),
            inputs=[wp.from_torch(source), clamp_activation, fuse_frame],
            outputs=[
                wp.from_torch(actions),
                wp.from_torch(observation),
                wp.from_torch(frame) if fuse_frame else None,
            ],
            device=str(source.device),
            stream=_wp_stream(source),
        )
        if fuse_frame:
            return
    else:
        if clamp_activation:
            torch.clamp(source, 0.0, 1.0, out=actions)
        else:
            copy_2d_(actions, source)
        observation.copy_(actions)
    if frame is not None:
        frame.add_(1)


@wp.kernel(enable_backward=False)
def masked_zero_reset_kernel(
    mask: wp.array[bool],
    actions: wp.array2d[float],
    prev_actions: wp.array2d[float],
    length: wp.array2d[float],
    force: wp.array2d[float],
    qfrc: wp.array2d[float],
    xfrc: wp.array2d[float],
):
    env, col = wp.tid()
    if not mask[env]:
        return
    if col < actions.shape[1]:
        actions[env, col] = 0.0
    if col < prev_actions.shape[1]:
        prev_actions[env, col] = 0.0
    if col < length.shape[1]:
        length[env, col] = 0.0
    if col < force.shape[1]:
        force[env, col] = 0.0
    if col < qfrc.shape[1]:
        qfrc[env, col] = 0.0
    if col < xfrc.shape[1]:
        xfrc[env, col] = 0.0


def masked_zero_reset_(
    mask: torch.Tensor,
    actions: torch.Tensor,
    prev_actions: torch.Tensor,
    length: torch.Tensor,
    force: torch.Tensor,
    qfrc: torch.Tensor,
    xfrc: torch.Tensor,
) -> None:
    buffers = (actions, prev_actions, length, force, qfrc, xfrc)
    if (
        mask.is_cuda
        and mask.dtype == torch.bool
        and mask.ndim == 1
        and all(
            t.device == mask.device
            and t.dtype == torch.float32
            and t.ndim == 2
            and t.shape[0] == mask.shape[0]
            for t in buffers
        )
    ):
        width = max(t.shape[1] for t in buffers)
        if mask.numel() and width:
            wp.launch(
                masked_zero_reset_kernel,
                dim=(mask.shape[0], width),
                inputs=[wp.from_torch(mask)],
                outputs=[wp.from_torch(t) for t in buffers],
                device=str(mask.device),
                stream=_wp_stream(mask),
            )
        return
    for tensor in buffers:
        masked_zero_2d_(tensor, mask)
