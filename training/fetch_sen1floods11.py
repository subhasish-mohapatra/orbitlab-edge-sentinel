"""Fetch Sen1Floods11 hand-labeled chips and store only 4 MOI-1B bands + labels."""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
from pathlib import Path
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np
import rasterio
from rasterio.warp import transform_bounds

logger = logging.getLogger(__name__)

BASE_SPLITS_URL = (
    "https://storage.googleapis.com/sen1floods11/v1.1/splits/flood_handlabeled/"
)
BASE_HAND_URL = (
    "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/"
)
SPLIT_CSVS: dict[str, str] = {
    "train": "flood_train_data.csv",
    "val": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",
}
# Exact 1-based Sentinel-2 L1C indices matching config/pipeline.yaml: blue, green, red, nir.
MOI1B_S2_BAND_INDICES = (2, 3, 4, 8)
EXPECTED_S2_BAND_NAMES = ("B2", "B3", "B4", "B8")
EXPECTED_CHIP_HW = (512, 512)
VALID_LABEL_VALUES = (-1, 0, 1)


def _open_with_retries(
    url: str,
    *,
    method: str = "GET",
    timeout_sec: float = 30.0,
    max_retries: int = 3,
) -> bytes:
    """Fetch URL bytes with exponential backoff; raises on persistent failure."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if resp.status < 200 or resp.status >= 300:
                    raise urllib.error.HTTPError(
                        url, resp.status, f"HTTP {resp.status}", resp.headers, None
                    )
                return b"" if method == "HEAD" else resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {403, 404}:
                raise
            if attempt < max_retries:
                backoff = min(8.0, float(2 ** (attempt - 1)))
                logger.warning(
                    "Retry %d/%d for %s after error: %s", attempt, max_retries, url, exc
                )
                time.sleep(backoff)
    assert last_exc is not None
    raise last_exc


def probe_split_urls(
    splits: tuple[str, ...],
    *,
    timeout_sec: float = 15.0,
    max_retries: int = 3,
) -> None:
    """Verify official GCS split CSV endpoints respond 200 OK before downloading."""
    for split_name in splits:
        if split_name not in SPLIT_CSVS:
            raise ValueError(
                f"Unknown split '{split_name}'; expected one of {sorted(SPLIT_CSVS)}"
            )
        url = BASE_SPLITS_URL + SPLIT_CSVS[split_name]
        _open_with_retries(
            url, method="HEAD", timeout_sec=timeout_sec, max_retries=max_retries
        )


def fetch_split_rows(
    split_name: str,
    *,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
) -> list[tuple[str, str, str]]:
    """Download and parse (chip_id, s2_filename, label_filename) for one split."""
    url = BASE_SPLITS_URL + SPLIT_CSVS[split_name]
    raw_csv = _open_with_retries(
        url, method="GET", timeout_sec=timeout_sec, max_retries=max_retries
    ).decode("utf-8")
    rows: list[tuple[str, str, str]] = []
    for parts in csv.reader(io.StringIO(raw_csv)):
        if len(parts) < 2:
            continue
        s1_name, label_name = parts[0].strip(), parts[1].strip()
        if not s1_name.endswith(".tif") or not label_name.endswith("_LabelHand.tif"):
            continue
        chip_id = label_name[: -len("_LabelHand.tif")]
        rows.append((chip_id, f"{chip_id}_S2Hand.tif", label_name))
    if not rows:
        raise ValueError(f"Split CSV '{url}' returned zero valid chip rows")
    return rows


def _download_to_path(
    url: str,
    dest_path: Path,
    *,
    timeout_sec: float = 60.0,
    max_retries: int = 3,
) -> None:
    """Download URL payload directly to dest_path."""
    payload = _open_with_retries(
        url, method="GET", timeout_sec=timeout_sec, max_retries=max_retries
    )
    dest_path.write_bytes(payload)


def _extract_s2_4band_and_bbox(
    s2_tif: Path,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Read bands (2, 3, 4, 8) as uint16 (4, 512, 512) and WGS84 bbox."""
    with rasterio.open(s2_tif) as src:
        if src.count < max(MOI1B_S2_BAND_INDICES):
            raise ValueError(f"{s2_tif.name} has {src.count} bands, expected >= 8")
        if src.descriptions and all(src.descriptions[i - 1] for i in MOI1B_S2_BAND_INDICES):
            actual = tuple(src.descriptions[i - 1] for i in MOI1B_S2_BAND_INDICES)
            if actual != EXPECTED_S2_BAND_NAMES:
                raise ValueError(
                    f"{s2_tif.name} band names {actual} != {EXPECTED_S2_BAND_NAMES}"
                )
        raw = src.read(MOI1B_S2_BAND_INDICES)
        if raw.shape != (4, *EXPECTED_CHIP_HW):
            raise ValueError(f"{s2_tif.name} shape {raw.shape} != (4, 512, 512)")
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"{s2_tif.name} contains non-finite pixel values")
        if src.crs is not None:
            left, bottom, right, top = transform_bounds(
                src.crs, "EPSG:4326", *src.bounds
            )
        else:
            left, bottom, right, top = src.bounds

    clipped = np.clip(raw, 0, 65535).astype(np.uint16)
    bbox = (float(left), float(bottom), float(right), float(top))
    if not all(np.isfinite(bbox)) or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        raise ValueError(f"{s2_tif.name} produced invalid bbox {bbox}")
    return clipped, bbox


def _extract_label_int8(label_tif: Path) -> np.ndarray:
    """Read LabelHand band 1 as int8 (512, 512) preserving {-1, 0, 1}."""
    with rasterio.open(label_tif) as src:
        arr = src.read(1)
    if arr.shape != EXPECTED_CHIP_HW:
        raise ValueError(f"{label_tif.name} shape {arr.shape} != {EXPECTED_CHIP_HW}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label_tif.name} contains non-finite values")
    unique_vals = set(np.unique(arr).tolist())
    if not unique_vals.issubset(VALID_LABEL_VALUES):
        raise ValueError(
            f"{label_tif.name} has unexpected label values {sorted(unique_vals)}"
        )
    return arr.astype(np.int8)


def _load_existing_npz_metadata(npz_path: Path) -> tuple[float, ...] | None:
    """Validate an existing cached .npz chip and return its saved bbox if valid."""
    if not npz_path.is_file():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            image = data["image"]
            label = data["label"]
            bbox = data["bbox"]
            if image.shape != (4, *EXPECTED_CHIP_HW) or image.dtype != np.uint16:
                return None
            if label.shape != EXPECTED_CHIP_HW or label.dtype != np.int8:
                return None
            if bbox.shape != (4,):
                return None
            return tuple(float(v) for v in bbox.tolist())
    except (OSError, KeyError, ValueError) as exc:
        logger.warning("Corrupt cached chip '%s' (%s); re-downloading", npz_path, exc)
        return None


def _process_single_chip(
    chip_id: str,
    s2_name: str,
    label_name: str,
    npz_path: Path,
    *,
    timeout_sec: float,
    max_retries: int,
) -> tuple[tuple[float, float, float, float], bool]:
    """Download, extract 4-band + label, save .npz, and delete temp GeoTIFFs."""
    existing_bbox = _load_existing_npz_metadata(npz_path)
    if existing_bbox is not None and len(existing_bbox) == 4:
        return (
            existing_bbox[0],
            existing_bbox[1],
            existing_bbox[2],
            existing_bbox[3],
        ), True

    s2_url = BASE_HAND_URL + "S2Hand/" + s2_name
    label_url = BASE_HAND_URL + "LabelHand/" + label_name
    with tempfile.TemporaryDirectory(prefix="sen1floods11_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        s2_tmp = tmp_root / s2_name
        label_tmp = tmp_root / label_name
        _download_to_path(
            s2_url, s2_tmp, timeout_sec=timeout_sec, max_retries=max_retries
        )
        _download_to_path(
            label_url, label_tmp, timeout_sec=timeout_sec, max_retries=max_retries
        )
        image_u16, bbox = _extract_s2_4band_and_bbox(s2_tmp)
        label_i8 = _extract_label_int8(label_tmp)

    npz_tmp = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        npz_tmp,
        image=image_u16,
        label=label_i8,
        bbox=np.asarray(bbox, dtype=np.float64),
    )
    npz_tmp.replace(npz_path)
    return bbox, False


def _save_manifest(
    output_dir: Path, entries: list[dict[str, Any]], splits: tuple[str, ...]
) -> Path:
    """Write dataset manifest.json atomically with split index and bbox records."""
    manifest_path = output_dir / "manifest.json"
    by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in splits}
    for entry in entries:
        by_split.setdefault(entry["split"], []).append(entry)

    payload = {
        "dataset": "Sen1Floods11_v1.1_handlabeled_4band",
        "bands": ["blue", "green", "red", "nir"],
        "s2_band_indices_1based": list(MOI1B_S2_BAND_INDICES),
        "chip_shape_chw": [4, *EXPECTED_CHIP_HW],
        "label_values": {"ignore": -1, "non_water": 0, "water": 1},
        "counts": {split: len(items) for split, items in by_split.items()},
        "splits": by_split,
    }
    tmp_path = manifest_path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(manifest_path)
    return manifest_path


def _fetch_split_chips(
    split_name: str,
    chips_dir: Path,
    *,
    max_per_split: int | None,
    timeout_sec: float,
    max_retries: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Download and verify all chips for one split, returning entries and counts."""
    rows = fetch_split_rows(
        split_name, timeout_sec=timeout_sec, max_retries=max_retries
    )
    if max_per_split is not None:
        rows = rows[:max_per_split]
    logger.info("Processing split '%s': %d chips", split_name, len(rows))

    entries: list[dict[str, Any]] = []
    downloaded = 0
    skipped = 0
    for idx, (chip_id, s2_name, label_name) in enumerate(rows, start=1):
        npz_path = chips_dir / f"{chip_id}.npz"
        bbox, was_skipped = _process_single_chip(
            chip_id,
            s2_name,
            label_name,
            npz_path,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
        )
        skipped += int(was_skipped)
        downloaded += int(not was_skipped)
        entries.append(
            {
                "chip_id": chip_id,
                "split": split_name,
                "file": f"chips/{chip_id}.npz",
                "bbox": list(bbox),
                "size_bytes": int(npz_path.stat().st_size),
            }
        )
        if idx % 25 == 0 or idx == len(rows):
            logger.info(
                "Split '%s' progress: %d/%d (downloaded=%d, skipped=%d)",
                split_name,
                idx,
                len(rows),
                downloaded,
                skipped,
            )
    return entries, downloaded, skipped


def fetch_dataset(
    output_dir: Path | str = Path("data/sen1floods11_4band"),
    *,
    splits: tuple[str, ...] = ("train", "val", "test", "bolivia"),
    max_per_split: int | None = None,
    timeout_sec: float = 60.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch Sen1Floods11 4-band chips and write manifest.json without keeping TIFFs."""
    out_root = Path(output_dir)
    chips_dir = out_root / "chips"
    chips_dir.mkdir(parents=True, exist_ok=True)
    if max_per_split is not None and max_per_split < 1:
        raise ValueError(f"max_per_split must be >= 1, got {max_per_split}")

    probe_split_urls(splits, timeout_sec=min(timeout_sec, 15.0), max_retries=max_retries)
    all_entries: list[dict[str, Any]] = []
    downloaded_total = 0
    skipped_total = 0

    for split_name in splits:
        entries, downloaded, skipped = _fetch_split_chips(
            split_name,
            chips_dir,
            max_per_split=max_per_split,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
        )
        all_entries.extend(entries)
        downloaded_total += downloaded
        skipped_total += skipped

    manifest_path = _save_manifest(out_root, all_entries, splits)
    return {
        "output_dir": str(out_root),
        "manifest_path": str(manifest_path),
        "total_entries": len(all_entries),
        "downloaded": downloaded_total,
        "skipped": skipped_total,
    }


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Sen1Floods11 4-band dataset fetching."""
    parser = argparse.ArgumentParser(
        description="Download Sen1Floods11 4-band (B2,B3,B4,B8) chips + LabelHand masks."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/sen1floods11_4band"),
        help="Target directory for .npz chips and manifest.json.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test", "bolivia"],
        choices=list(SPLIT_CSVS.keys()),
        help="Splits to fetch.",
    )
    parser.add_argument(
        "--max-per-split",
        type=int,
        default=None,
        help="Optional chip cap per split for smoke testing.",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    """CLI entry point for Sen1Floods11 4-band fetcher."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = _parse_args()
    summary = fetch_dataset(
        output_dir=args.output_dir,
        splits=tuple(args.splits),
        max_per_split=args.max_per_split,
        timeout_sec=args.timeout,
        max_retries=args.retries,
    )
    logger.info("Fetch complete: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
