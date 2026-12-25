
"""Обучение LSTM и TCN с early stopping + кривые обучения."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data_utils import (
    build_neural_tensors,
    chronological_split,
    compute_train_stats,
    load_daily,
    make_dataset,
    make_pivot,
    project_root,
    split_indices,
)
from .metrics import wape, mae, rmse
from .models import LSTMBase, ResidualTCN, count_parameters


def set_seed(seed: int = 42):
    import random

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


def predict_neural(
    net: nn.Module,
    arch: str,
    indices: np.ndarray,
    tensors: dict,
    mean: np.ndarray,
    std: np.ndarray,
    season: np.ndarray,
    dates,
) -> np.ndarray:
    """Инференс в физических единицах."""
    net.eval()
    parts = []

    with torch.no_grad():
        for st in range(0, len(indices), 1024):
            kk = indices[st:st + 1024]

            pred = net(
                tensors["s"][kk],
                tensors["c"][kk],
                tensors["m"][kk],
            ).cpu().numpy()

            parts.append(pred)

    v = np.concatenate(parts)
    M = tensors["M"][indices]

    return np.maximum(v * std[M] + mean[M], 0.0)


def score_wape(
    pred: np.ndarray,
    indices: np.ndarray,
    A: np.ndarray,
    tensors: dict,
) -> float:
    actual = A[
        tensors["T"][indices],
        tensors["M"][indices],
    ]

    return wape(actual, pred)


def score_all_metrics(
    pred: np.ndarray,
    indices: np.ndarray,
    A: np.ndarray,
    tensors: dict,
) -> dict:
    """Рассчитывает WAPE, MAE и RMSE."""
    actual = A[
        tensors["T"][indices],
        tensors["M"][indices],
    ]

    return {
        "wape_pct": wape(actual, pred),
        "mae_t": mae(actual, pred),
        "rmse_t": rmse(actual, pred),
    }


def _build_net(
    arch: str,
    n_materials: int,
    cfg: dict,
) -> nn.Module:
    if arch == "LSTM":
        return LSTMBase(
            n_materials,
            hidden=cfg.get("hidden_size", 64),
            emb_dim=cfg.get("embedding_dim", 8),
        )

    return ResidualTCN(
        n_materials,
        channels=cfg.get("channels", 48),
        dilations=tuple(
            cfg.get("dilations", [1, 2, 4, 8])
        ),
        emb_dim=cfg.get("embedding_dim", 8),
    )


def early_stop_train(
    arch: str,
    tensors: dict,
    idx_tr: np.ndarray,
    idx_va: np.ndarray,
    A: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    season: np.ndarray,
    dates,
    n_materials: int,
    cfg: dict,
    seed: int = 42,
) -> Tuple[nn.Module, List[dict], int]:

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    net = _build_net(
        arch,
        n_materials,
        cfg,
    ).to(device)

    lr = cfg.get("lr", 8e-4)
    weight_decay = cfg.get("weight_decay", 1e-4)
    max_epochs = cfg.get("max_epochs", 100)
    patience = cfg.get("patience", 2)
    batch_size = cfg.get("batch_size", 256)

    opt = torch.optim.AdamW(
        net.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=0.5,
        patience=4,
    )

    loader_tr = DataLoader(
        make_dataset(tensors, arch, idx_tr),
        batch_size=batch_size,
        shuffle=True,
    )

    loader_va = DataLoader(
        make_dataset(tensors, arch, idx_va),
        batch_size=batch_size,
        shuffle=False,
    )

    history: List[dict] = []

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    patience_left = patience

    for epoch in range(1, max_epochs + 1):
        net.train()
        tr_losses = []

        for h, c, m, y, w in loader_tr:
            h = h.to(device)
            c = c.to(device)
            m = m.to(device)
            y = y.to(device)
            w = w.to(device)

            opt.zero_grad()

            pred = net(h, c, m)

            loss = (
                nn.functional.smooth_l1_loss(
                    pred,
                    y,
                    reduction="none",
                    beta=0.5,
                ) * w
            ).mean()

            loss.backward()

            nn.utils.clip_grad_norm_(
                net.parameters(),
                1.0,
            )

            opt.step()
            tr_losses.append(float(loss.detach()))

        train_loss = float(np.mean(tr_losses))

        net.eval()
        va_losses = []

        with torch.no_grad():
            for h, c, m, y, w in loader_va:
                h = h.to(device)
                c = c.to(device)
                m = m.to(device)
                y = y.to(device)
                w = w.to(device)

                pred = net(h, c, m)

                loss = (
                    nn.functional.smooth_l1_loss(
                        pred,
                        y,
                        reduction="none",
                        beta=0.5,
                    ) * w
                ).mean()

                va_losses.append(float(loss.detach()))

        val_loss = float(np.mean(va_losses))

        sched.step(val_loss)

        history.append({
            "epoch": epoch,
            "arch": arch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = copy.deepcopy(
                net.state_dict()
            )
            best_epoch = epoch
            patience_left = patience
        else:
            patience_left -= 1

        if (
            epoch % 5 == 0
            or epoch == max_epochs
            or patience_left <= 0
        ):
            print(
                f"  [{arch}] ep {epoch:02d}  "
                f"train={train_loss:.5f}  "
                f"val={val_loss:.5f}"
            )

        if patience_left <= 0:
            print(
                f"  Early stop at epoch {epoch} "
                f"(best epoch={best_epoch})"
            )
            break

    if best_state is None:
        raise RuntimeError(
            f"{arch}: не удалось сохранить лучшие веса."
        )

    net.load_state_dict(best_state)
    net.cpu()

    return net, history, best_epoch


def refit(
    arch: str,
    tensors: dict,
    idx_tv: np.ndarray,
    n_materials: int,
    cfg: dict,
    epochs: int,
    seed: int = 42,
) -> nn.Module:

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    net = _build_net(
        arch,
        n_materials,
        cfg,
    ).to(device)

    opt = torch.optim.AdamW(
        net.parameters(),
        lr=cfg.get("lr", 8e-4),
        weight_decay=cfg.get("weight_decay", 1e-4),
    )

    loader = DataLoader(
        make_dataset(tensors, arch, idx_tv),
        batch_size=cfg.get("batch_size", 256),
        shuffle=True,
    )

    epochs = max(1, int(epochs))

    for _ in range(epochs):
        net.train()

        for h, c, m, y, w in loader:
            h = h.to(device)
            c = c.to(device)
            m = m.to(device)
            y = y.to(device)
            w = w.to(device)

            opt.zero_grad()

            pred = net(h, c, m)

            loss = (
                nn.functional.smooth_l1_loss(
                    pred,
                    y,
                    reduction="none",
                    beta=0.5,
                ) * w
            ).mean()

            loss.backward()

            nn.utils.clip_grad_norm_(
                net.parameters(),
                1.0,
            )

            opt.step()

    net.cpu()

    return net


def save_checkpoint(
    path: Path,
    arch: str,
    state_dict: dict,
    mean: np.ndarray,
    std: np.ndarray,
    season: np.ndarray,
    materials: list,
    seq: int,
    meta: dict,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "arch": arch,
            "state_dict": state_dict,
            "mean": mean,
            "std": std,
            "season": season,
            "materials": materials,
            "seq": seq,
            "meta": meta,
        },
        path,
    )


def load_checkpoint(
    path: Path,
    n_materials: int,
    cfg: dict | None = None,
):
    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    arch = ckpt["arch"]
    cfg = cfg or {}

    net = _build_net(
        arch,
        n_materials,
        cfg,
    )

    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    return net, ckpt


def plot_learning_curves(
    history: List[dict],
    out_path: Path,
):
    hist_df = pd.DataFrame(history)

    if hist_df.empty:
        return

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 4.5),
    )

    for ax, arch, c_tr, c_va in zip(
        axes,
        ["LSTM", "TCN"],
        ["#1f77b4", "#2ca02c"],
        ["#ff7f0e", "#d62728"],
    ):
        sub = hist_df[hist_df.arch == arch]

        if sub.empty:
            continue

        ax.plot(
            sub.epoch,
            sub.train_loss,
            label=f"{arch} Train",
            color=c_tr,
            lw=2,
        )

        ax.plot(
            sub.epoch,
            sub.val_loss,
            label=f"{arch} Validation",
            color=c_va,
            ls="--",
            lw=2,
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Weighted Smooth L1 Loss")
        ax.set_title(
            f"{arch} — Train / Validation Loss"
        )
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        "Learning curves",
        fontsize=12,
    )

    plt.tight_layout()

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        out_path,
        dpi=140,
    )

    plt.close(fig)

    fig2, ax2 = plt.subplots(
        figsize=(10, 4.5)
    )

    for arch, c_tr, c_va in [
        ("LSTM", "#1f77b4", "#ff7f0e"),
        ("TCN", "#2ca02c", "#d62728"),
    ]:
        sub = hist_df[hist_df.arch == arch]

        if sub.empty:
            continue

        ax2.plot(
            sub.epoch,
            sub.train_loss,
            label=f"{arch} Train",
            color=c_tr,
        )

        ax2.plot(
            sub.epoch,
            sub.val_loss,
            label=f"{arch} Validation",
            color=c_va,
            ls="--",
        )

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Weighted Smooth L1 Loss")
    ax2.set_title("Train / Validation Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    fig2.savefig(
        out_path.parent / "learning_curves_combined.png",
        dpi=140,
    )

    plt.close(fig2)


def run_training(
    retrain: bool = False,
    data_path: Path | None = None,
) -> pd.DataFrame:

    root = project_root()

    cfg_path = (
        root / "configs" / "experiment.yaml"
    )

    try:
        import yaml

        with open(
            cfg_path,
            encoding="utf-8",
        ) as f:
            cfg = yaml.safe_load(f) or {}

    except Exception:
        cfg = {}

    seed = cfg.get("seed", 42)
    seq = cfg.get("sequence_length", 56)

    train_ratio = cfg.get("train_ratio", 0.70)
    valid_ratio = cfg.get("valid_ratio", 0.15)

    lstm_cfg = cfg.get("lstm", {})
    tcn_cfg = cfg.get("tcn", {})

    set_seed(seed)

    df = load_daily(data_path)

    A, dates, materials = make_pivot(df)
    n, j = A.shape

    train_end, valid_end = chronological_split(
        n,
        train_ratio,
        valid_ratio,
    )

    print(f"Data: {A.shape[0]} days × {j} materials")
    print(
        f"Train: {dates[0].date()} → "
        f"{dates[train_end - 1].date()}"
    )
    print(
        f"Valid: {dates[train_end].date()} → "
        f"{dates[valid_end - 1].date()}"
    )
    print(
        f"Test:  {dates[valid_end].date()} → "
        f"{dates[-1].date()}"
    )

    mean, std, season = compute_train_stats(
        A,
        dates,
        train_end,
    )

    tensors = build_neural_tensors(
        A,
        dates,
        mean,
        std,
        season,
        seq,
    )

    idx_tr, idx_va, idx_te, idx_tv = split_indices(
        tensors["T"],
        train_end,
        valid_end,
    )

    ckpt_dir = (
        root
        / cfg.get("paths", {}).get(
            "checkpoints",
            "checkpoints",
        )
    )

    results_dir = (
        root
        / cfg.get("paths", {}).get(
            "results",
            "results",
        )
    )

    ckpt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_all: List[dict] = []
    metrics = []

    for arch, model_cfg in [
        ("LSTM", lstm_cfg),
        ("TCN", tcn_cfg),
    ]:
        print(f"\n=== {arch} ===")

        val_path = (
            ckpt_dir / f"{arch}_validation.pt"
        )

        final_path = (
            ckpt_dir / f"{arch}_final.pt"
        )

        if retrain or not val_path.exists():
            net_val, hist, best_ep = early_stop_train(
                arch,
                tensors,
                idx_tr,
                idx_va,
                A,
                mean,
                std,
                season,
                dates,
                j,
                model_cfg,
                seed=seed,
            )

            history_all.extend(hist)

            save_checkpoint(
                val_path,
                arch,
                net_val.state_dict(),
                mean,
                std,
                season,
                materials,
                seq,
                {
                    "best_epoch": best_ep,
                    "split": "train_only",
                },
            )

            net_final = refit(
                arch,
                tensors,
                idx_tv,
                j,
                model_cfg,
                epochs=best_ep,
                seed=seed,
            )

            save_checkpoint(
                final_path,
                arch,
                net_final.state_dict(),
                mean,
                std,
                season,
                materials,
                seq,
                {
                    "refit_epochs": best_ep,
                    "split": "train_plus_val",
                },
            )

        else:
            print(
                f"  Загрузка готовых весов "
                f"{val_path.name} / {final_path.name}"
            )

            net_val, _ = load_checkpoint(
                val_path,
                j,
                model_cfg,
            )

            net_final, _ = load_checkpoint(
                final_path,
                j,
                model_cfg,
            )

            best_ep = None

        pred_va = predict_neural(
            net_val,
            arch,
            idx_va,
            tensors,
            mean,
            std,
            season,
            dates,
        )

        pred_te = predict_neural(
            net_final,
            arch,
            idx_te,
            tensors,
            mean,
            std,
            season,
            dates,
        )

        va = score_all_metrics(
            pred_va,
            idx_va,
            A,
            tensors,
        )

        te = score_all_metrics(
            pred_te,
            idx_te,
            A,
            tensors,
        )

        print(
            f"  Validation: "
            f"WAPE={va['wape_pct']:.3f}%  "
            f"MAE={va['mae_t']:.4f} т  "
            f"RMSE={va['rmse_t']:.4f} т"
        )

        print(
            f"  Test: "
            f"WAPE={te['wape_pct']:.3f}%  "
            f"MAE={te['mae_t']:.4f} т  "
            f"RMSE={te['rmse_t']:.4f} т"
        )

        n_params = count_parameters(net_final)

        print(
            f"  Параметров: {n_params:,}"
        )

        metrics.append({
            "model": arch,
            "validation_wape_pct": va["wape_pct"],
            "validation_mae_t": va["mae_t"],
            "validation_rmse_t": va["rmse_t"],
            "test_wape_pct": te["wape_pct"],
            "test_mae_t": te["mae_t"],
            "test_rmse_t": te["rmse_t"],
            "best_epoch": best_ep,
            "n_params": n_params,
        })

    metrics_df = pd.DataFrame(metrics)

    metrics_df.to_csv(
        results_dir / "neural_metrics.csv",
        index=False,
    )

    if history_all:
        pd.DataFrame(history_all).to_csv(
            results_dir / "learning_curves.csv",
            index=False,
        )

        plot_learning_curves(
            history_all,
            results_dir / "learning_curves.png",
        )

        print(
            f"\nКривые обучения → "
            f"{results_dir / 'learning_curves.png'}"
        )

    print("Метрики сохранены в results/")

    return metrics_df
