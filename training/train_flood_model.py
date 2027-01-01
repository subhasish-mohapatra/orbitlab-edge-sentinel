"""Train flood segmentation U-Net on 4-band Sen1Floods11 chips and export ONNX."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters.normalizer import normalize_frame_chw
from src.inference.onnx_engine import compute_file_sha256
from src.schemas import PipelineConfig, load_config
from training.model import (
    MobileNetV2FloodUNet,
    build_model,
    count_trainable_parameters,
)

logger = logging.getLogger(__name__)

_MAX_EXPORTED_ONNX_MB = 15.0
_MAX_ORT_119_IR_VERSION = 10
_PARITY_MAX_ABS_DIFF = 1e-4


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _apply_global_illumination_scale(
    frame_chw: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply mild per-band gain in [0.90, 1.10] (p=0.5) on raw full frame."""
    arr = np.ascontiguousarray(frame_chw, dtype=np.float32)
    if rng.random() < 0.5:
        gain = rng.uniform(0.90, 1.10, size=(4, 1, 1)).astype(np.float32)
        arr = arr * gain
    return np.clip(
        np.nan_to_num(arr, nan=0.0, posinf=65535.0, neginf=0.0), 0.0, 65535.0
    )


def _sample_valid_crop(
    image_chw: np.ndarray,
    label_hw: np.ndarray,
    tile_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a tile_size x tile_size crop preferring regions with valid labels."""
    _, height, width = image_chw.shape
    if height < tile_size or width < tile_size:
        raise ValueError(
            f"Chip shape ({height}, {width}) smaller than tile_size={tile_size}"
        )
    max_top = height - tile_size
    max_left = width - tile_size
    min_valid = max(64, int(0.05 * tile_size * tile_size))

    best_coords = (0, 0)
    best_valid = -1
    for _ in range(6):
        top = int(rng.integers(0, max_top + 1))
        left = int(rng.integers(0, max_left + 1))
        patch_lbl = label_hw[top : top + tile_size, left : left + tile_size]
        valid_count = int(np.sum(patch_lbl >= 0))
        if valid_count >= min_valid:
            best_coords = (top, left)
            break
        if valid_count > best_valid:
            best_valid = valid_count
            best_coords = (top, left)

    top, left = best_coords
    return (
        image_chw[:, top : top + tile_size, left : left + tile_size],
        label_hw[top : top + tile_size, left : left + tile_size],
    )


def _apply_geometric_augmentations(
    crop_chw: np.ndarray,
    crop_label: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply random horizontal/vertical flips and 90-degree rotations."""
    if rng.random() < 0.5:
        crop_chw = crop_chw[:, :, ::-1]
        crop_label = crop_label[:, ::-1]
    if rng.random() < 0.5:
        crop_chw = crop_chw[:, ::-1, :]
        crop_label = crop_label[::-1, :]
    rot_k = int(rng.integers(0, 4))
    if rot_k:
        crop_chw = np.rot90(crop_chw, k=rot_k, axes=(1, 2))
        crop_label = np.rot90(crop_label, k=rot_k, axes=(0, 1))
    return (
        np.ascontiguousarray(crop_chw, dtype=np.float32),
        np.ascontiguousarray(crop_label, dtype=np.int64),
    )


class Sen1Floods4BandDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """4-band Sen1Floods11 dataset running full-frame normalize_frame_chw first."""

    def __init__(
        self,
        data_root: Path,
        entries: list[dict[str, Any]],
        *,
        tile_size: int,
        is_train: bool,
        seed: int = 42,
    ) -> None:
        self._data_root = data_root
        self._entries = list(entries)
        self._tile_size = tile_size
        self._is_train = is_train
        self._base_seed = seed

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self._entries[index]
        npz_path = self._data_root / entry["file"]
        with np.load(npz_path, allow_pickle=False) as payload:
            raw_chw = payload["image"]
            label_hw = payload["label"]

        if raw_chw.shape[0] != 4:
            raise ValueError(f"{npz_path} expected 4 channels, got {raw_chw.shape}")
        if self._is_train:
            worker_info = torch.utils.data.get_worker_info()
            worker_seed = self._base_seed + index * 1009 + (
                worker_info.id if worker_info else 0
            )
            rng = np.random.default_rng(
                worker_seed + int(torch.randint(0, 100000, (1,)).item())
            )
            scaled_chw = _apply_global_illumination_scale(raw_chw, rng)
            norm_chw = normalize_frame_chw(scaled_chw)
            crop_chw, crop_lbl = _sample_valid_crop(
                norm_chw, label_hw, self._tile_size, rng
            )
            aug_chw, aug_lbl = _apply_geometric_augmentations(crop_chw, crop_lbl, rng)
            return torch.from_numpy(aug_chw), torch.from_numpy(aug_lbl)

        norm_chw = normalize_frame_chw(raw_chw)
        return torch.from_numpy(norm_chw), torch.from_numpy(
            np.ascontiguousarray(label_hw, dtype=np.int64)
        )


def compute_masked_bce_dice_loss(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Compute 0.5*BCEWithLogits + 0.5*Dice ignoring all targets == -1."""
    if logits.shape[1] != 1:
        raise ValueError(f"Expected 1 output channel, got {logits.shape}")
    valid_mask = (targets >= 0).unsqueeze(1)
    valid_f = valid_mask.to(dtype=torch.float32)
    valid_count = valid_f.sum()
    if float(valid_count.item()) == 0.0:
        return logits.sum() * 0.0

    binary_targets = (targets == 1).unsqueeze(1).to(dtype=torch.float32)
    logits_fp32 = logits.float()
    bce_map = F.binary_cross_entropy_with_logits(
        logits_fp32, binary_targets, reduction="none"
    )
    bce = (bce_map * valid_f).sum() / valid_count.clamp_min(1.0)

    probs = torch.sigmoid(logits_fp32) * valid_f
    tgt_masked = binary_targets * valid_f
    intersection = (probs * tgt_masked).sum()
    denom = probs.sum() + tgt_masked.sum()
    dice = 1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)
    return 0.5 * bce + 0.5 * dice


def _infer_tiled_logits(
    model: torch.nn.Module,
    image_nchw: torch.Tensor,
    tile_size: int,
    use_amp: bool,
) -> torch.Tensor:
    """Mirror OnnxFloodEngine tile_size slicing on eval images."""
    batch, _, height, width = image_nchw.shape
    if height == tile_size and width == tile_size:
        with torch.amp.autocast("cuda", enabled=use_amp):
            return model(image_nchw)

    logits_out = torch.empty(
        (batch, 1, height, width), device=image_nchw.device, dtype=torch.float32
    )
    for top in range(0, height, tile_size):
        bottom = min(top + tile_size, height)
        tile_h = bottom - top
        for left in range(0, width, tile_size):
            right = min(left + tile_size, width)
            tile_w = right - left
            tile = image_nchw[:, :, top:bottom, left:right]
            pad_h, pad_w = tile_size - tile_h, tile_size - tile_w
            if pad_h > 0 or pad_w > 0:
                tile = F.pad(tile, (0, pad_w, 0, pad_h), mode="replicate")
            with torch.amp.autocast("cuda", enabled=use_amp):
                tile_logits = model(tile).float()
            logits_out[:, :, top:bottom, left:right] = tile_logits[:, :, :tile_h, :tile_w]
    return logits_out


def _train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Run one training epoch and return mean masked BCE+Dice loss."""
    model.train()
    total_loss = 0.0
    steps = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = compute_masked_bce_dice_loss(logits, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.item())
        steps += 1
    return total_loss / max(1, steps)


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    tile_size: int,
    prob_threshold: float,
    use_amp: bool,
) -> dict[str, Any]:
    """Evaluate Water IoU/F1 and masked loss strictly ignoring label == -1."""
    model.eval()
    tp = fp = fn = tn = 0
    total_loss = 0.0
    batches = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = _infer_tiled_logits(model, images, tile_size, use_amp)
        loss = compute_masked_bce_dice_loss(logits, targets)
        total_loss += float(loss.item())
        batches += 1

        probs = torch.sigmoid(logits.float()).squeeze(1)
        valid = targets >= 0
        preds = probs >= prob_threshold
        truth = targets == 1
        tp += int((preds & truth & valid).sum().item())
        fp += int((preds & (~truth) & valid).sum().item())
        fn += int(((~preds) & truth & valid).sum().item())
        tn += int(((~preds) & (~truth) & valid).sum().item())

    iou_denom = tp + fp + fn
    f1_denom = 2 * tp + fp + fn
    valid_pixels = tp + fp + fn + tn
    return {
        "loss": total_loss / max(1, batches),
        "water_iou": float(tp / iou_denom) if iou_denom > 0 else 0.0,
        "water_f1": float((2 * tp) / f1_denom) if f1_denom > 0 else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "overall_accuracy": float((tp + tn) / valid_pixels) if valid_pixels > 0 else 0.0,
        "valid_pixels": valid_pixels,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _verify_onnx_parity(
    onnx_path: Path,
    export_model: torch.nn.Module,
    tile_size: int,
) -> float:
    """Verify ONNX Runtime execution, [0, 1] probability bounds, and PyTorch parity."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(12345)
    test_np = rng.uniform(0.0, 1.0, size=(1, 4, tile_size, tile_size)).astype(np.float32)
    with torch.no_grad():
        torch_out = export_model(torch.from_numpy(test_np)).numpy()
    ort_out = np.asarray(
        session.run(["flood_prob"], {"input": test_np})[0], dtype=np.float32
    )
    if not np.all(np.isfinite(ort_out)):
        raise ValueError("ONNX output contains non-finite values")
    if float(ort_out.min()) < 0.0 or float(ort_out.max()) > 1.0:
        raise ValueError(f"ONNX output outside [0, 1]: [{ort_out.min()}, {ort_out.max()}]")
    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_abs_diff >= _PARITY_MAX_ABS_DIFF:
        raise ValueError(
            f"ONNX parity check failed: max_abs_diff={max_abs_diff:.6e} >= {_PARITY_MAX_ABS_DIFF}"
        )
    return max_abs_diff


def _save_compatible_onnx(onnx_path: Path) -> int:
    """Clamp IR version <= 10 for onnxruntime 1.19.2 and ensure single-file .onnx."""
    proto = onnx.load(str(onnx_path), load_external_data=True)
    if proto.ir_version > _MAX_ORT_119_IR_VERSION:
        proto.ir_version = _MAX_ORT_119_IR_VERSION
    onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
    onnx.checker.check_model(str(onnx_path))

    sidecar_data = onnx_path.with_name(onnx_path.name + ".data")
    if sidecar_data.exists():
        sidecar_data.unlink()
    return int(proto.ir_version)


def _export_to_onnx_and_verify(
    model_cpu: torch.nn.Module,
    onnx_path: Path,
    *,
    arch: str,
    tile_size: int,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export segmentation model (with sigmoid) to ONNX and verify ORT parity."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_model = build_model(
        arch, in_channels=4, apply_sigmoid=True, pretrained=False
    )
    export_model.load_state_dict(model_cpu.state_dict())
    export_model.eval()

    dummy = torch.rand((1, 4, tile_size, tile_size), dtype=torch.float32)
    torch.onnx.export(
        export_model,
        (dummy,),
        str(onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["flood_prob"],
        dynamic_axes={"input": {0: "batch"}, "flood_prob": {0: "batch"}},
        dynamo=False,
    )
    ir_version = _save_compatible_onnx(onnx_path)
    size_bytes = onnx_path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    if size_mb >= _MAX_EXPORTED_ONNX_MB:
        raise ValueError(
            f"Exported ONNX size {size_mb:.4f} MB >= {_MAX_EXPORTED_ONNX_MB} MB cap"
        )
    return {
        "onnx_path": str(onnx_path),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_mb, 4),
        "sha256": compute_file_sha256(onnx_path),
        "ir_version": ir_version,
        "opset_version": int(opset_version),
        "max_abs_diff": _verify_onnx_parity(onnx_path, export_model, tile_size),
        "param_count": int(count_trainable_parameters(export_model)),
    }


def _load_manifest_splits(data_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load and validate manifest.json split index."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = payload.get("splits")
    if not isinstance(splits, dict) or not splits.get("train"):
        raise ValueError(f"Manifest '{manifest_path}' missing non-empty 'train' split")
    return splits


def _build_eval_loaders(
    data_dir: Path,
    splits: dict[str, list[dict[str, Any]]],
    tile_size: int,
    batch_size: int,
    num_workers: int,
) -> dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]]:
    """Construct deterministic evaluation DataLoaders for val, test, and bolivia."""
    loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]] = {}
    for split_name in ("val", "test", "bolivia"):
        entries = splits.get(split_name, [])
        if not entries:
            logger.warning("Split '%s' is empty in manifest; skipping", split_name)
            continue
        ds = Sen1Floods4BandDataset(
            data_dir, entries, tile_size=tile_size, is_train=False
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=min(batch_size, len(entries)),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON atomically via temp file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _build_optimizer(model: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
    """Create AdamW optimizer with differential encoder/decoder LRs when applicable."""
    if isinstance(model, MobileNetV2FloodUNet):
        param_groups = [
            {"params": list(model.encoder_parameters()), "lr": lr * 0.25},
            {"params": list(model.decoder_parameters()), "lr": lr},
        ]
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=1e-4)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)


def _fit_best_checkpoint(
    model: torch.nn.Module,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    eval_loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]],
    device: torch.device,
    *,
    tile_size: int,
    prob_threshold: float,
    epochs: int,
    lr: float,
    use_amp: bool,
    best_ckpt_path: Path,
) -> tuple[int, float, list[dict[str, Any]]]:
    """Train across epochs and persist best validation Water IoU state dict."""
    optimizer = _build_optimizer(model, lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_iou = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        train_loss = _train_one_epoch(model, train_loader, optimizer, scaler, device, use_amp)
        scheduler.step()
        val_metrics = (
            evaluate_split(
                model, eval_loaders["val"], device,
                tile_size=tile_size, prob_threshold=prob_threshold, use_amp=use_amp,
            )
            if "val" in eval_loaders
            else {"loss": train_loss, "water_iou": 0.0, "water_f1": 0.0}
        )
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_water_iou": val_metrics["water_iou"],
            "val_water_f1": val_metrics["water_f1"],
        })
        logger.info(
            "Epoch %d/%d train_loss=%.4f val_loss=%.4f val_iou=%.4f val_f1=%.4f",
            epoch, epochs, train_loss, val_metrics["loss"],
            val_metrics["water_iou"], val_metrics["water_f1"],
        )
        if val_metrics["water_iou"] > best_val_iou:
            best_val_iou = val_metrics["water_iou"]
            best_epoch = epoch
            torch.save(model.state_dict(), best_ckpt_path)
    return best_epoch, best_val_iou, history


def _build_manifest_payload(
    config: PipelineConfig,
    *,
    arch: str,
    model_name: str,
    timestamp: str,
    split_metrics: dict[str, Any],
    export_info: dict[str, Any],
) -> dict[str, Any]:
    """Build model_manifest.json payload with architecture and provenance metadata."""
    return {
        "model_name": model_name,
        "arch": arch,
        "normalization_order": "full_frame_before_crop",
        "synthetic_corruptions_in_training": False,
        "timestamp_utc": timestamp,
        "required_bands": list(config.input.required_bands),
        "tile_size": config.runtime.tile_size,
        "flood_prob_threshold": config.inference.flood_prob_threshold,
        "sigmoid_embedded": True,
        "normalization": "src.adapters.normalizer.normalize_frame_chw (p2-p98 per-band)",
        **export_info,
        "eval_summary": {
            name: {
                "water_iou": vals["water_iou"],
                "water_f1": vals["water_f1"],
                "precision": vals["precision"],
                "recall": vals["recall"],
            }
            for name, vals in split_metrics.items()
        },
    }


def _save_run_artifacts(
    config: PipelineConfig,
    *,
    arch: str,
    metrics_path: Path,
    model_manifest_path: Path,
    run_meta: dict[str, Any],
    split_metrics: dict[str, Any],
    history: list[dict[str, Any]],
    export_info: dict[str, Any],
) -> dict[str, Any]:
    """Write training_metrics.json and model_manifest.json and return metrics dict."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_name = "MobileNetV2FloodUNet" if arch == "mobilenetv2" else "CompactFloodUNet"
    metrics_payload = {
        "arch": arch,
        "model_name": model_name,
        "normalization_order": "full_frame_before_crop",
        "synthetic_corruptions_in_training": False,
        "timestamp_utc": timestamp,
        **run_meta,
        "splits": split_metrics,
        "history": history,
        "export": export_info,
    }
    manifest_payload = _build_manifest_payload(
        config,
        arch=arch,
        model_name=model_name,
        timestamp=timestamp,
        split_metrics=split_metrics,
        export_info=export_info,
    )
    _write_json(metrics_path, metrics_payload)
    _write_json(model_manifest_path, manifest_payload)
    return metrics_payload


def _evaluate_and_export_best(
    best_ckpt: Path,
    eval_loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]],
    device: torch.device,
    target_onnx: Path,
    *,
    arch: str,
    tile_size: int,
    prob_threshold: float,
    use_amp: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reload best CPU state_dict, evaluate all holdout splits, and export ONNX."""
    state_dict = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    model_cpu = build_model(arch, in_channels=4, apply_sigmoid=False, pretrained=False)
    model_cpu.load_state_dict(state_dict)
    model_eval = model_cpu.to(device)
    split_metrics = {
        name: evaluate_split(
            model_eval, loader, device,
            tile_size=tile_size, prob_threshold=prob_threshold, use_amp=use_amp,
        )
        for name, loader in eval_loaders.items()
    }
    export_info = _export_to_onnx_and_verify(
        model_cpu, target_onnx, arch=arch, tile_size=tile_size, opset_version=17
    )
    return split_metrics, export_info


def _build_loaders(
    data_dir: Path,
    tile_size: int,
    batch_size: int,
    seed: int,
    num_workers: int,
    use_amp: bool,
) -> tuple[DataLoader[tuple[torch.Tensor, torch.Tensor]], dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]]]:
    """Build training and holdout DataLoaders from dataset manifest."""
    splits = _load_manifest_splits(data_dir)
    train_ds = Sen1Floods4BandDataset(
        data_dir, splits["train"], tile_size=tile_size, is_train=True, seed=seed
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_amp,
    )
    eval_loaders = _build_eval_loaders(data_dir, splits, tile_size, batch_size, num_workers)
    return train_loader, eval_loaders


def train_and_export(
    config: PipelineConfig,
    *,
    arch: str = "compact",
    pretrained: bool = True,
    data_dir: Path = Path("data/sen1floods11_4band"),
    onnx_output_path: Path | None = None,
    metrics_path: Path = Path("experiments/training_metrics.json"),
    model_manifest_path: Path = Path("models/model_manifest.json"),
    epochs: int = 30,
    batch_size: int = 8,
    lr: float = 1e-3,
    seed: int = 42,
    num_workers: int = 2,
    force_cpu: bool = False,
) -> dict[str, Any]:
    """Train flood segmentation model, evaluate splits, and export verified ONNX."""
    set_deterministic_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    use_amp = device.type == "cuda"
    tile_size, prob_thr = config.runtime.tile_size, config.inference.flood_prob_threshold
    train_loader, eval_loaders = _build_loaders(
        data_dir, tile_size, batch_size, seed, num_workers, use_amp
    )
    model = build_model(arch, in_channels=4, apply_sigmoid=False, pretrained=pretrained).to(device)
    with tempfile.TemporaryDirectory(prefix="flood_ckpt_") as ckpt_dir:
        best_ckpt = Path(ckpt_dir) / "best_model.pt"
        best_epoch, best_val_iou, history = _fit_best_checkpoint(
            model, train_loader, eval_loaders, device, tile_size=tile_size,
            prob_threshold=prob_thr, epochs=epochs, lr=lr, use_amp=use_amp,
            best_ckpt_path=best_ckpt,
        )
        split_metrics, export_info = _evaluate_and_export_best(
            best_ckpt, eval_loaders, device, onnx_output_path or Path(config.inference.model_path),
            arch=arch, tile_size=tile_size, prob_threshold=prob_thr, use_amp=use_amp,
        )
    run_meta = {
        "device": str(device), "epochs": epochs, "batch_size": batch_size, "lr": lr,
        "best_epoch": best_epoch, "best_val_water_iou": best_val_iou,
    }
    return _save_run_artifacts(
        config, arch=arch, metrics_path=metrics_path, model_manifest_path=model_manifest_path,
        run_meta=run_meta, split_metrics=split_metrics, history=history, export_info=export_info,
    )


def _parse_args() -> argparse.Namespace:
    """Parse CLI options for flood model training and ONNX export."""
    parser = argparse.ArgumentParser(description="Train flood segmentation U-Net and export ONNX.")
    parser.add_argument("--config", type=Path, default=Path("config/pipeline.yaml"))
    parser.add_argument("--arch", choices=("compact", "mobilenetv2"), default="mobilenetv2")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sen1floods11_4band"))
    parser.add_argument("--onnx-out", type=Path, default=None)
    parser.add_argument("--metrics-out", type=Path, default=Path("experiments/training_metrics.json"))
    parser.add_argument("--manifest-out", type=Path, default=Path("models/model_manifest.json"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    """CLI entry point for training and verified ONNX export."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = _parse_args()
    cfg = load_config(args.config)
    train_and_export(
        cfg,
        arch=args.arch,
        pretrained=not args.no_pretrained,
        data_dir=args.data_dir,
        onnx_output_path=args.onnx_out,
        metrics_path=args.metrics_out,
        model_manifest_path=args.manifest_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        num_workers=args.num_workers,
        force_cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
