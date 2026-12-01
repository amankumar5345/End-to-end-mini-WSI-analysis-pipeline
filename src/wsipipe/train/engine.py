"""Config-driven training engine with AMP, cosine schedule and early stopping."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from wsipipe.config import TrainPipelineConfig
from wsipipe.eval.metrics import (
    binary_metrics,
    bootstrap_ci_by_slide,
    roc_curve_points,
)
from wsipipe.models.classifier import build_model, save_checkpoint
from wsipipe.tiling.dataset import TileDataset
from wsipipe.tiling.image_dataset import ImageTileDataset
from wsipipe.train.augment import build_eval_transform, build_train_transform
from wsipipe.train.losses import build_loss, class_weights_from_labels
from wsipipe.utils import resolve_device, save_json, set_seed


def _load_split_frames(cfg: TrainPipelineConfig) -> dict[str, pd.DataFrame]:
    manifest = pd.read_parquet(cfg.data.manifest)
    splits = pd.read_csv(cfg.data.split)
    if not {"slide_id", "split"}.issubset(splits.columns):
        raise ValueError("split file needs slide_id, split columns")
    df = manifest.merge(splits[["slide_id", "split"]], on="slide_id", how="left")
    if df["split"].isna().any():
        missing = df.loc[df["split"].isna(), "slide_id"].unique()[:5]
        raise ValueError(f"tiles for unassigned slides: {list(missing)}")
    n = df.groupby("slide_id")["split"].nunique()
    if (n > 1).any():
        raise AssertionError(f"slide leakage detected: {n[n > 1].index.tolist()[:5]}")
    if "label" not in df.columns:
        raise ValueError("manifest needs a label column")
    out = {
        name: df[df["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")
    }
    return out


def _make_dataset(
    df: pd.DataFrame,
    cfg: TrainPipelineConfig,
    *,
    train: bool,
) -> torch.utils.data.Dataset:
    if train:
        transform = build_train_transform(cfg.model.input_size, cfg.model.mean, cfg.model.std)
    else:
        transform = build_eval_transform(cfg.model.input_size, cfg.model.mean, cfg.model.std)

    stain = None
    if cfg.data.stain_method and cfg.data.stain_method.lower() != "none":
        import cv2

        from wsipipe.stain.macenko import MacenkoNormalizer
        from wsipipe.stain.reinhard import ReinhardNormalizer

        if not cfg.data.stain_reference:
            raise ValueError("stain_method set but data.stain_reference is empty")
        ref = cv2.cvtColor(
            cv2.imread(cfg.data.stain_reference, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
        )
        if cfg.data.stain_method.lower() == "macenko":
            stain = MacenkoNormalizer(ref)
        elif cfg.data.stain_method.lower() == "reinhard":
            stain = ReinhardNormalizer(ref)
        else:
            raise ValueError(f"unknown stain method {cfg.data.stain_method}")

    if "path" in df.columns:
        root = Path(cfg.data.manifest).parent
        return ImageTileDataset(df, transform=transform, stain=stain, root=root)
    slides = pd.read_csv(cfg.data.slide_paths)
    mapping = dict(zip(slides["slide_id"].astype(str), slides["path"].astype(str), strict=True))
    return TileDataset(df, mapping, transform=transform, stain=stain)


def _loader(
    ds: torch.utils.data.Dataset,
    cfg: TrainPipelineConfig,
    *,
    shuffle: bool,
    batch_size: int,
    device: str,
) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=cfg.data.num_workers,
        pin_memory=device.startswith("cuda"),
        drop_last=shuffle and len(ds) > batch_size,
        persistent_workers=cfg.data.num_workers > 0,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    criterion: nn.Module | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    model.eval()
    probs: list[float] = []
    labels: list[int] = []
    slides: list[str] = []
    tiles: list[str] = []
    total_loss = 0.0
    n = 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        logits = model(images)
        if criterion is not None:
            total_loss += float(criterion(logits, targets)) * len(targets)
        n += len(targets)
        p = torch.softmax(logits, dim=1)[:, 1]
        probs.extend(p.detach().cpu().tolist())
        labels.extend(targets.detach().cpu().tolist())
        slides.extend(batch["slide_id"])
        tiles.extend(batch["tile_id"])
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float)
    metrics = binary_metrics(y, p) if len(y) else {}
    metrics["loss"] = total_loss / max(n, 1)
    pred_df = pd.DataFrame({"tile_id": tiles, "slide_id": slides, "label": y, "prob": p})
    return metrics, pred_df


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    *,
    amp: bool,
    scaler: Any | None,
    grad_clip: float = 0.0,
    max_batches: int = 0,
) -> dict[str, float]:
    model.train()
    running = 0.0
    n = 0
    correct = 0
    use_amp = amp and device.startswith("cuda")
    for step, batch in enumerate(loader):
        if max_batches and step >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        running += float(loss.detach()) * len(targets)
        n += len(targets)
        correct += int((logits.argmax(1) == targets).sum())
    return {"loss": running / max(n, 1), "accuracy": correct / max(n, 1), "n": float(n)}


def _plot_curves(history: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_title("loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["val_auc"], marker="o")
    axes[1].set_title("validation AUC")
    axes[1].set_ylim(0, 1.02)
    axes[2].plot(history["epoch"], history["lr"])
    axes[2].set_title("learning rate")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.set_xticks(history["epoch"].tolist())
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fit(cfg: TrainPipelineConfig) -> dict[str, Any]:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = _load_split_frames(cfg)
    train_df, val_df, test_df = frames["train"], frames["val"], frames["test"]
    if train_df.empty:
        raise ValueError("empty training split")
    print(
        f"tiles train={len(train_df)} val={len(val_df)} test={len(test_df)} | "
        f"slides train={train_df['slide_id'].nunique()} val={val_df['slide_id'].nunique()} "
        f"test={test_df['slide_id'].nunique()} | device={device}"
    )

    train_ds = _make_dataset(train_df, cfg, train=True)
    val_ds = _make_dataset(val_df, cfg, train=False)
    test_ds = _make_dataset(test_df, cfg, train=False)
    train_loader = _loader(
        train_ds, cfg, shuffle=True, batch_size=cfg.train.batch_size, device=device
    )
    val_loader = _loader(val_ds, cfg, shuffle=False, batch_size=cfg.model.batch_size, device=device)
    test_loader = _loader(
        test_ds, cfg, shuffle=False, batch_size=cfg.model.batch_size, device=device
    )

    model = build_model(
        cfg.model.arch,
        cfg.data.num_classes,
        pretrained=cfg.model.pretrained,
    ).to(device)

    class_weights = None
    if cfg.train.use_class_weights:
        class_weights = class_weights_from_labels(
            train_df["label"].to_numpy(), cfg.data.num_classes
        ).to(device)
        print(f"class weights: {class_weights.detach().cpu().tolist()}")
    criterion = build_loss(
        cfg.train.loss,
        class_weights=class_weights,
        gamma=cfg.train.focal_gamma,
        label_smoothing=cfg.train.label_smoothing,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.train.epochs, 1)
    )
    use_amp = cfg.train.amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    writer = None
    if cfg.train.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(out_dir / "tensorboard"))

    history: list[dict[str, Any]] = []
    best_auc = -1.0
    best_loss = float("inf")
    best_epoch = -1
    best_state = copy.deepcopy(model.state_dict())
    patience = 0

    for epoch in range(1, cfg.train.epochs + 1):
        start = time.time()
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            amp=use_amp,
            scaler=scaler,
            grad_clip=cfg.train.grad_clip,
            max_batches=cfg.train.limit_train_batches,
        )
        val_metrics, _ = evaluate(model, val_loader, device, criterion)
        lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics.get("loss", float("nan")),
            "val_accuracy": val_metrics.get("accuracy", float("nan")),
            "val_auc": val_metrics.get("auc", float("nan")),
            "val_f1": val_metrics.get("f1", float("nan")),
            "lr": lr,
            "seconds": time.time() - start,
        }
        history.append(row)
        print(
            f"epoch {epoch}/{cfg.train.epochs} "
            f"train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
            f"val_auc={row['val_auc']:.4f} val_f1={row['val_f1']:.4f} ({row['seconds']:.1f}s)"
        )
        if writer is not None:
            for key in ["train_loss", "val_loss", "val_auc", "val_f1", "lr"]:
                writer.add_scalar(key, row[key], epoch)

        score = val_metrics.get("auc", float("nan"))
        improved = (np.isfinite(score) and score > best_auc + 1e-6) or (
            not np.isfinite(score) and val_metrics.get("loss", float("inf")) < best_loss
        )
        if improved:
            best_auc = float(score) if np.isfinite(score) else best_auc
            best_loss = float(val_metrics.get("loss", best_loss))
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
            save_checkpoint(
                out_dir / "best.pt",
                model,
                arch=cfg.model.arch,
                num_classes=cfg.data.num_classes,
                class_names=cfg.data.class_names,
                input_size=cfg.model.input_size,
                mean=cfg.model.mean,
                std=cfg.model.std,
                provenance=cfg.data.provenance,
                config=cfg.to_dict(),
                epoch=epoch,
                val_metrics=val_metrics,
            )
        else:
            patience += 1
            if patience >= cfg.train.early_stopping_patience:
                print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    if writer is not None:
        writer.close()

    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "history.csv", index=False)
    _plot_curves(history_df, out_dir / "training_curves.png")

    model.load_state_dict(best_state)
    save_checkpoint(
        out_dir / "last.pt",
        model,
        arch=cfg.model.arch,
        num_classes=cfg.data.num_classes,
        class_names=cfg.data.class_names,
        input_size=cfg.model.input_size,
        mean=cfg.model.mean,
        std=cfg.model.std,
        provenance=cfg.data.provenance,
        config=cfg.to_dict(),
        epoch=best_epoch,
    )

    test_metrics: dict[str, Any] = {}
    test_pred = pd.DataFrame()
    bootstrap: dict[str, Any] = {}
    if not test_df.empty:
        test_metrics, test_pred = evaluate(model, test_loader, device, criterion)
        test_pred.to_csv(out_dir / "test_predictions.csv", index=False)
        bootstrap = bootstrap_ci_by_slide(
            test_pred,
            threshold=cfg.eval.confusion_threshold,
            n_boot=cfg.eval.bootstrap_n,
            seed=cfg.eval.bootstrap_seed,
        )
        fpr, tpr = roc_curve_points(test_pred["label"], test_pred["prob"])
        np.savetxt(
            out_dir / "test_roc.csv",
            np.column_stack([fpr, tpr]),
            delimiter=",",
            header="fpr,tpr",
            comments="",
        )

    metrics = {
        "provenance": cfg.data.provenance,
        "synthetic_data": bool(cfg.data.synthetic),
        "device": device,
        "best_epoch": best_epoch,
        "epochs_run": len(history_df),
        "train_tiles": len(train_df),
        "val_tiles": len(val_df),
        "test_tiles": len(test_df),
        "train_slides": int(train_df["slide_id"].nunique()),
        "test_slides": int(test_df["slide_id"].nunique()),
        "class_weights": (
            class_weights.detach().cpu().tolist() if class_weights is not None else None
        ),
        "test": test_metrics,
        "test_bootstrap_by_slide": bootstrap,
        "config": cfg.to_dict(),
    }
    save_json(out_dir / "metrics.json", metrics)
    return metrics
