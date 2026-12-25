"""Экспорт Residual TCN в ONNX + проверка эквивалентности + latency."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .data_utils import project_root
from .models import ResidualTCN, count_parameters
from .train import load_checkpoint


def export_tcn(
    ckpt_path: Path | None = None,
    onnx_path: Path | None = None,
    opset: int = 17,
    seq: int = 56,
) -> Path:
    root = project_root()
    ckpt_path = ckpt_path or (root / "checkpoints" / "TCN_final.pt")
    onnx_path = onnx_path or (root / "models" / "tcn.onnx")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # конфиг как при обучении
    tcn_cfg = {"channels": 48, "dilations": [1, 2, 4, 8], "embedding_dim": 8}
    n_materials = 9

    net, ckpt = load_checkpoint(ckpt_path, n_materials, tcn_cfg)
    net.eval()

    # dummy batch
    B = 4
    h = torch.randn(B, seq, dtype=torch.float32)
    cal = torch.randn(B, 6, dtype=torch.float32)
    material = torch.randint(0, n_materials, (B,), dtype=torch.int64)

    torch.onnx.export(
        net,
        (h, cal, material),
        str(onnx_path),
        input_names=["h", "cal", "material"],
        output_names=["pred"],
        dynamic_axes={
            "h": {0: "batch"},
            "cal": {0: "batch"},
            "material": {0: "batch"},
            "pred": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    n_params = count_parameters(net)
    print(f"ONNX saved → {onnx_path}")
    print(f"  size: {size_mb:.3f} MB | params: {n_params:,} | opset: {opset}")
    return onnx_path


def check_equivalence(
    ckpt_path: Path | None = None,
    onnx_path: Path | None = None,
    seq: int = 56,
    n_batches: int = 5,
    batch_size: int = 32,
) -> float:
    import onnxruntime as ort

    root = project_root()
    ckpt_path = ckpt_path or (root / "checkpoints" / "TCN_final.pt")
    onnx_path = onnx_path or (root / "models" / "tcn.onnx")

    tcn_cfg = {"channels": 48, "dilations": [1, 2, 4, 8], "embedding_dim": 8}
    net, _ = load_checkpoint(ckpt_path, 9, tcn_cfg)
    net.eval()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    max_abs = 0.0
    for _ in range(n_batches):
        h = torch.randn(batch_size, seq)
        cal = torch.randn(batch_size, 6)
        material = torch.randint(0, 9, (batch_size,))

        with torch.no_grad():
            pt = net(h, cal, material).numpy()

        ort_out = sess.run(
            None,
            {
                "h": h.numpy(),
                "cal": cal.numpy(),
                "material": material.numpy(),
            },
        )[0]

        diff = np.max(np.abs(pt - ort_out))
        max_abs = max(max_abs, float(diff))

    print(f"Max abs diff (PyTorch vs ONNX Runtime): {max_abs:.2e}")
    assert max_abs < 1e-4, f"Слишком большое расхождение: {max_abs}"
    return max_abs


def measure_latency(
    onnx_path: Path | None = None,
    seq: int = 56,
    batch_size: int = 1,
    n_warmup: int = 20,
    n_runs: int = 200,
) -> dict:
    import onnxruntime as ort

    root = project_root()
    onnx_path = onnx_path or (root / "models" / "tcn.onnx")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    h = np.random.randn(batch_size, seq).astype(np.float32)
    cal = np.random.randn(batch_size, 6).astype(np.float32)
    material = np.random.randint(0, 9, size=(batch_size,)).astype(np.int64)
    feeds = {"h": h, "cal": cal, "material": material}

    for _ in range(n_warmup):
        sess.run(None, feeds)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, feeds)
        times.append((time.perf_counter() - t0) * 1000)  # ms

    arr = np.asarray(times)
    stats = {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
        "batch_size": batch_size,
        "n_runs": n_runs,
        "device": "CPU",
    }
    print(
        f"Latency CPU (batch={batch_size}): "
        f"p50={stats['p50_ms']:.3f} ms | "
        f"p95={stats['p95_ms']:.3f} ms | "
        f"p99={stats['p99_ms']:.3f} ms"
    )
    return stats


if __name__ == "__main__":
    path = export_tcn()
    check_equivalence(onnx_path=path)
    measure_latency(onnx_path=path, batch_size=1)
    measure_latency(onnx_path=path, batch_size=9)  # все 9 материалов сразу