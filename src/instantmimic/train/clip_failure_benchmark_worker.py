"""Clip failure benchmark worker, run as ``python -m`` by the training benchmark.

Training launches it through ``PersistentClipFailureBenchmarkWorker`` so the
benchmark owns its own CUDA graphs and compiled kernels in a separate process.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

from instantmimic.train.clip_failure_analysis import (
    load_analysis_runtime,
    run_lafan_clip_failure_analysis_with_runtime,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one clip failure benchmark in an isolated subprocess."
    )
    parser.add_argument("--config-name", type=str, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--mode", type=str, default="anchor")
    parser.add_argument("--anchor-stride", type=int)
    parser.add_argument("--window-steps", type=int)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-cuda-graph", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--clip-indices", type=int, nargs="*", default=None)
    parser.add_argument("--persistent", action="store_true")
    return parser.parse_args()


def _write_response(response_path: Path, payload: dict[str, object]) -> None:
    response_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = response_path.with_suffix(response_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload), encoding="utf-8")
    temp_path.replace(response_path)


def _run_persistent(args: argparse.Namespace) -> int:
    runtime = None
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            request = json.loads(line)
            command = str(request.get("command", "run"))
            response_path = request.get("response_path")
            if response_path is None:
                raise RuntimeError(
                    "Persistent benchmark request missing response_path."
                )
            response_path = Path(str(response_path))

            if command == "close":
                _write_response(response_path, {"ok": True})
                break

            if command != "run":
                _write_response(
                    response_path,
                    {"ok": False, "error": f"Unknown command: {command}"},
                )
                continue

            try:
                checkpoint_path = Path(str(request["checkpoint"]))
                if runtime is None:
                    runtime = load_analysis_runtime(
                        checkpoint_path=checkpoint_path,
                        batch_size=int(args.batch_size),
                        seed=args.seed,
                        use_cuda_graph=bool(args.use_cuda_graph),
                        compile=bool(args.compile),
                    )
                result = run_lafan_clip_failure_analysis_with_runtime(
                    runtime=runtime,
                    config_name=args.config_name,
                    checkpoint_path=checkpoint_path,
                    mode=str(request.get("mode", args.mode)),
                    anchor_stride=int(request["anchor_stride"]),
                    window_steps=int(request["window_steps"]),
                    clip_indices=request.get("clip_indices", None),
                    output_root=Path(str(request["output_root"])),
                    video=False,
                )
                _write_response(
                    response_path,
                    {
                        "ok": True,
                        "output_root": str(Path(result["output_root"]).resolve()),
                    },
                )
            except Exception as exc:  # noqa: BLE001 - isolate each worker request
                _write_response(
                    response_path,
                    {
                        "ok": False,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                )
    finally:
        if runtime is not None:
            runtime.close()
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()
    if args.persistent:
        return _run_persistent(args)
    missing = [
        name
        for name in ("checkpoint", "anchor_stride", "window_steps", "output_root")
        if getattr(args, name) is None
    ]
    if missing:
        missing_flags = ", ".join(f"--{name.replace('_', '-')}" for name in missing)
        raise SystemExit("Missing required one-shot argument(s): " + missing_flags)
    runtime = load_analysis_runtime(
        checkpoint_path=args.checkpoint,
        batch_size=args.batch_size,
        seed=args.seed,
        use_cuda_graph=bool(args.use_cuda_graph),
        compile=bool(args.compile),
    )
    try:
        result = run_lafan_clip_failure_analysis_with_runtime(
            runtime=runtime,
            config_name=args.config_name,
            checkpoint_path=args.checkpoint,
            mode=args.mode,
            anchor_stride=args.anchor_stride,
            window_steps=args.window_steps,
            clip_indices=args.clip_indices,
            output_root=args.output_root,
            video=False,
        )
    finally:
        runtime.close()
    print(Path(result["output_root"]).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
