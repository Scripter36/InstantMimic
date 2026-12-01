"""The persistent clip failure benchmark worker starts from an installed package."""

import json

from instantmimic.train.clip_failure_benchmark import (
    PersistentClipFailureBenchmarkWorker,
)


def test_persistent_worker_launches_and_answers_close(tmp_path, monkeypatch):
    # Training starts the worker from the repository root; any directory must work.
    monkeypatch.chdir(tmp_path)
    worker = PersistentClipFailureBenchmarkWorker(
        config_name="unused",
        output_root=tmp_path / "benchmark",
        batch_size=1,
        use_cuda_graph=False,
        compile=False,
        timeout_seconds=120.0,
    )
    worker.close()

    response = tmp_path / "benchmark" / "_worker_responses" / "request_000001.json"
    assert response.exists(), worker.log_path.read_text(encoding="utf-8")
    assert json.loads(response.read_text(encoding="utf-8")) == {"ok": True}
    assert worker._process.returncode == 0
