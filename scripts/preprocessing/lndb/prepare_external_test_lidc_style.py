#!/usr/bin/env python3
"""
Convert LNDb MetaImage volumes (.mhd/.raw) and nodule annotations into a
LIDC_Dataset3D-compatible external test dataset.

The key invariant is that LNDb annotation coordinates are handled in physical
space. For each nodule, the script:
  1. reads the original .mhd with SimpleITK, preserving spacing/origin/direction;
  2. optionally reorients with SimpleITK DICOMOrient while preserving physical space;
  3. optionally resamples to a target voxel spacing;
  4. maps the original physical nodule center into the processed image space;
  5. crops/pads a fixed-size HU patch around that mapped center;
  6. writes LIDC-style img_<nodule_idx>.nii.gz and seg_<nodule_idx>.nii.gz;
  7. writes a split.csv that can be loaded by LIDC_Dataset3D.

Intensity is kept in HU. The existing LIDC dataloader performs clamp/rescale at
runtime, so writing normalized images here would double-normalize the data.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import SimpleITK as sitk
except ImportError as exc:  # pragma: no cover - depends on runtime env
    raise SystemExit(
        "SimpleITK is required. Install it in the preprocessing environment "
        "or run this script in the same environment used for medical image IO."
    ) from exc


LIDC_SEMANTIC_ATTRS = [
    "subtlety", "internalStructure", "calcification", "sphericity",
    "margin", "lobulation", "spiculation", "texture", "malignancy",
]

LNDB_TO_LIDC_ATTR = {
    "Texture": "texture",
    "Calcification": "calcification",
    "InternalStructure": "internalStructure",
    "Lobulation": "lobulation",
    "Malignancy": "malignancy",
    "Margin": "margin",
    "Sphericity": "sphericity",
    "Spiculation": "spiculation",
    "Subtlety": "subtlety",
}


def parse_triplet(value: str | None, cast=float) -> tuple | None:
    if value is None:
        return None
    value = value.strip()
    if value.lower() in {"", "none", "null"}:
        return None
    parts = [p.strip() for p in value.replace("x", ",").split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Expected three comma-separated values, got: {value}")
    return tuple(cast(p) for p in parts)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict[str, object]], fieldnames: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def lndb_stem(lndb_id: str) -> str:
    return f"LNDb-{int(float(lndb_id)):04d}"


def label_from_row(row: dict[str, str], label_mode: str) -> int | None:
    if row.get("label_id", "") != "":
        return int(float(row["label_id"]))

    malignancy = float(row["Malignancy"])
    if label_mode == "strict":
        if malignancy <= 2:
            return 0
        if malignancy >= 4:
            return 1
        return None

    # LIDC-like: round first, then remove indeterminate 3.
    rounded = int(round(malignancy))
    if rounded == 3:
        return None
    return int(rounded > 3)


def maybe_orient(image: "sitk.Image", target_orientation: str | None) -> "sitk.Image":
    if not target_orientation:
        return image
    return sitk.DICOMOrient(image, target_orientation)


def maybe_resample(
    image: "sitk.Image",
    target_spacing: tuple[float, float, float] | None,
    default_value: float,
    interpolator,
) -> "sitk.Image":
    if target_spacing is None:
        return image

    old_spacing = np.asarray(image.GetSpacing(), dtype=float)
    old_size = np.asarray(image.GetSize(), dtype=int)
    new_spacing = np.asarray(target_spacing, dtype=float)
    new_size = np.maximum(1, np.round(old_size * old_spacing / new_spacing).astype(int))

    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(interpolator)
    resampler.SetOutputSpacing(tuple(float(x) for x in new_spacing))
    resampler.SetSize([int(x) for x in new_size])
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetDefaultPixelValue(float(default_value))
    return resampler.Execute(image)


def crop_or_pad_array(
    image: "sitk.Image",
    center_physical: tuple[float, float, float],
    crop_size_xyz: tuple[int, int, int],
    pad_value: float,
) -> tuple["sitk.Image", tuple[float, float, float], tuple[int, int, int], tuple[float, float, float]]:
    arr = sitk.GetArrayFromImage(image)  # z, y, x
    size_xyz = np.asarray(image.GetSize(), dtype=int)
    crop_xyz = np.asarray(crop_size_xyz, dtype=int)

    center_cidx = np.asarray(image.TransformPhysicalPointToContinuousIndex(center_physical), dtype=float)
    start_xyz = np.floor(center_cidx - crop_xyz / 2.0).astype(int)
    end_xyz = start_xyz + crop_xyz

    src_start_xyz = np.maximum(start_xyz, 0)
    src_end_xyz = np.minimum(end_xyz, size_xyz)
    dst_start_xyz = src_start_xyz - start_xyz
    dst_end_xyz = dst_start_xyz + (src_end_xyz - src_start_xyz)

    crop_zyx = np.full((crop_xyz[2], crop_xyz[1], crop_xyz[0]), pad_value, dtype=arr.dtype)
    if np.all(src_end_xyz > src_start_xyz):
        crop_zyx[
            dst_start_xyz[2]:dst_end_xyz[2],
            dst_start_xyz[1]:dst_end_xyz[1],
            dst_start_xyz[0]:dst_end_xyz[0],
        ] = arr[
            src_start_xyz[2]:src_end_xyz[2],
            src_start_xyz[1]:src_end_xyz[1],
            src_start_xyz[0]:src_end_xyz[0],
        ]

    crop_img = sitk.GetImageFromArray(crop_zyx)
    crop_img.SetSpacing(image.GetSpacing())
    crop_img.SetDirection(image.GetDirection())
    crop_origin = image.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in start_xyz))
    crop_img.SetOrigin(crop_origin)

    center_in_crop = tuple(float(v) for v in (center_cidx - start_xyz))
    return crop_img, center_in_crop, tuple(int(v) for v in start_xyz), tuple(float(v) for v in center_cidx)


def make_sphere_mask(
    ref: "sitk.Image",
    center_in_crop_xyz: tuple[float, float, float],
    diameter_mm: float,
) -> "sitk.Image":
    size_x, size_y, size_z = ref.GetSize()
    spacing = np.asarray(ref.GetSpacing(), dtype=float)
    radius = max(float(diameter_mm) / 2.0, min(spacing) / 2.0)

    zz, yy, xx = np.ogrid[:size_z, :size_y, :size_x]
    cx, cy, cz = center_in_crop_xyz
    dist2 = ((xx - cx) * spacing[0]) ** 2 + ((yy - cy) * spacing[1]) ** 2 + ((zz - cz) * spacing[2]) ** 2
    mask_arr = (dist2 <= radius ** 2).astype(np.uint8)

    mask = sitk.GetImageFromArray(mask_arr)
    mask.CopyInformation(ref)
    return mask


def process_row(
    row: dict[str, str],
    images_dir: Path,
    output_root: Path,
    target_orientation: str | None,
    target_spacing: tuple[float, float, float] | None,
    crop_size: tuple[int, int, int],
    pad_value: float,
    label_mode: str,
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    label = label_from_row(row, label_mode=label_mode)
    if label is None:
        return None, None

    lndb_id = str(int(float(row["LNDbID"])))
    stem = lndb_stem(lndb_id)
    mhd_path = images_dir / f"{stem}.mhd"
    if not mhd_path.exists():
        raise FileNotFoundError(f"Missing image for LNDbID={lndb_id}: {mhd_path}")

    finding_id = int(float(row["FindingID"]))
    patient_id = stem
    study_uid = "LNDb"
    series_uid = stem
    rel_dir = Path(patient_id) / study_uid / series_uid
    out_dir = output_root / "preprocessed_crop" / "data" / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    original = sitk.ReadImage(str(mhd_path))
    oriented = maybe_orient(original, target_orientation)
    resampled = maybe_resample(
        oriented,
        target_spacing=target_spacing,
        default_value=pad_value,
        interpolator=sitk.sitkLinear,
    )

    center_physical = (float(row["x"]), float(row["y"]), float(row["z"]))
    crop_img, center_in_crop, crop_start_idx, processed_center_cidx = crop_or_pad_array(
        resampled,
        center_physical=center_physical,
        crop_size_xyz=crop_size,
        pad_value=pad_value,
    )
    mask = make_sphere_mask(crop_img, center_in_crop, diameter_mm=float(row.get("DiamEq_Rad") or row.get("DiamEq_R") or 3.0))

    img_name = f"img_{finding_id}.nii.gz"
    seg_name = f"seg_{finding_id}.nii.gz"
    seg_rater_name = f"seg_{finding_id}_0.nii.gz"
    sitk.WriteImage(crop_img, str(out_dir / img_name), useCompression=True)
    sitk.WriteImage(mask, str(out_dir / seg_name), useCompression=True)
    # LIDC_Dataset3D(split="test") also loads per-reader masks named seg_<nodule_idx>_<ann_idx>.nii.gz.
    sitk.WriteImage(mask, str(out_dir / seg_rater_name), useCompression=True)

    malignancy_value = float(row["Malignancy"])
    split_row: dict[str, object] = {
        "uid": row.get("sample_id") or f"{lndb_id}_{finding_id}",
        "patient_id": patient_id,
        "study_instance_uid": study_uid,
        "series_instance_uid": series_uid,
        "scan_id": lndb_id,
        "nodule_idx": finding_id,
        "finding_id": finding_id,
        "LNDbID": lndb_id,
        "sample_id": row.get("sample_id") or f"{lndb_id}_{finding_id}",
        "malignancy": int(round(malignancy_value)),
        "malignancy_mean": malignancy_value,
        "malignancy_round": row.get("malignancy_round") or int(round(malignancy_value)),
        "Malignant": label,
        "DiamEq_Rad": row.get("DiamEq_Rad", ""),
        "NodType": row.get("NodType", ""),
        "annotation_idx": 0,
        "annotation_num": 1,
        "annotation_id": finding_id,
        "Fold": 0,
        "Split": "test",
        "source_dataset": "LNDb",
        "path": str(rel_dir),
        "filename": img_name,
        "original_split": row.get("split", "external_test"),
        "center_x_physical": center_physical[0],
        "center_y_physical": center_physical[1],
        "center_z_physical": center_physical[2],
        "center_x_processed_index": processed_center_cidx[0],
        "center_y_processed_index": processed_center_cidx[1],
        "center_z_processed_index": processed_center_cidx[2],
        "crop_start_x_processed_index": crop_start_idx[0],
        "crop_start_y_processed_index": crop_start_idx[1],
        "crop_start_z_processed_index": crop_start_idx[2],
    }

    for src, dst in LNDB_TO_LIDC_ATTR.items():
        if row.get(src, "") == "":
            continue
        split_row[dst] = int(round(float(row[src])))

    meta_row = {
        "sample_id": split_row["sample_id"],
        "mhd_path": str(mhd_path),
        "output_image": str(out_dir / img_name),
        "output_mask": str(out_dir / seg_name),
        "output_rater_mask": str(out_dir / seg_rater_name),
        "original_size_xyz": list(original.GetSize()),
        "original_spacing_xyz": list(original.GetSpacing()),
        "original_origin_xyz": list(original.GetOrigin()),
        "original_direction": list(original.GetDirection()),
        "processed_size_xyz": list(resampled.GetSize()),
        "processed_spacing_xyz": list(resampled.GetSpacing()),
        "processed_origin_xyz": list(resampled.GetOrigin()),
        "processed_direction": list(resampled.GetDirection()),
        "crop_size_xyz": list(crop_size),
        "target_orientation": target_orientation or "none",
        "target_spacing_xyz": list(target_spacing) if target_spacing is not None else "none",
    }
    return split_row, meta_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LNDb external test data in LIDC-style NIfTI layout.")
    parser.add_argument("--lndb-root", type=Path, default=Path("/mnt/D/ykmchen/LNDb"))
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--labels-csv", type=Path, default=None,
                        help="Nodule-level CSV. Defaults to LNDb_external_test_round.csv under lndb-root.")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Dataset root to create. Defaults to <lndb-root>/LIDC_style_external_test.")
    parser.add_argument("--target-orientation", default="LPS",
                        help="SimpleITK DICOM orientation code, e.g. LPS or RAI. Use 'none' to skip.")
    parser.add_argument("--target-spacing", default="1,1,1",
                        help="Target spacing x,y,z in mm. Use 'none' to keep original spacing after orientation.")
    parser.add_argument("--crop-size", default="256,256,32", help="Crop size x,y,z in voxels.")
    parser.add_argument("--pad-value", type=float, default=-1024.0)
    parser.add_argument("--label-mode", choices=["round", "strict"], default="round",
                        help="Used only when label_id is absent. round matches LIDC's round-then-drop-3 behavior.")
    parser.add_argument("--require-nod", action="store_true", help="Keep only rows with NodType == nod.")
    parser.add_argument("--min-diameter", type=float, default=0.0, help="Optional minimum DiamEq_Rad in mm.")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N rows for smoke testing.")
    args = parser.parse_args()

    images_dir = args.images_dir or args.lndb_root / "LNDb_external_test_CTlevel_images"
    labels_csv = args.labels_csv or args.lndb_root / "LNDb_external_test_round.csv"
    output_root = args.output_root or args.lndb_root / "LIDC_style_external_test"
    target_orientation = None if args.target_orientation.lower() == "none" else args.target_orientation
    target_spacing = parse_triplet(args.target_spacing, float)
    crop_size = parse_triplet(args.crop_size, int)
    if crop_size is None:
        raise SystemExit("--crop-size cannot be none")

    rows = read_rows(labels_csv)
    if args.require_nod:
        rows = [r for r in rows if r.get("NodType", "").lower() == "nod"]
    if args.min_diameter > 0:
        rows = [r for r in rows if float(r.get("DiamEq_Rad") or r.get("DiamEq_R") or 0) >= args.min_diameter]
    if args.limit is not None:
        rows = rows[:args.limit]

    split_rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, object]] = []
    skipped = 0

    for row in rows:
        split_row, meta_row = process_row(
            row,
            images_dir=images_dir,
            output_root=output_root,
            target_orientation=target_orientation,
            target_spacing=target_spacing,
            crop_size=crop_size,
            pad_value=args.pad_value,
            label_mode=args.label_mode,
        )
        if split_row is None:
            skipped += 1
            continue
        split_rows.append(split_row)
        meta_rows.append(meta_row)

    base_fields = [
        "uid", "patient_id", "study_instance_uid", "series_instance_uid", "scan_id", "nodule_idx",
        "finding_id", "LNDbID", "sample_id", "malignancy", "malignancy_mean", "malignancy_round",
        "Malignant", "DiamEq_Rad", "NodType", "annotation_idx", "annotation_num", "annotation_id",
        "Fold", "Split", "source_dataset", "path", "filename", "original_split",
        "center_x_physical", "center_y_physical", "center_z_physical",
        "center_x_processed_index", "center_y_processed_index", "center_z_processed_index",
        "crop_start_x_processed_index", "crop_start_y_processed_index", "crop_start_z_processed_index",
    ]
    fieldnames = base_fields + [a for a in LIDC_SEMANTIC_ATTRS if any(a in r for r in split_rows)]
    split_csv = output_root / "preprocessed" / "splits" / "split.csv"
    metadata_csv = output_root / "preprocessed" / "metadata_lndb_preprocess.csv"
    write_rows(split_csv, split_rows, fieldnames)
    write_rows(metadata_csv, meta_rows, meta_rows[0].keys() if meta_rows else [])

    dist = Counter(int(r["Malignant"]) for r in split_rows)
    scans = len({r["LNDbID"] for r in split_rows})
    print(f"Wrote images under: {output_root / 'preprocessed_crop' / 'data'}")
    print(f"Wrote split CSV: {split_csv}")
    print(f"Wrote metadata CSV: {metadata_csv}")
    print(f"Nodules: {len(split_rows)} | scans: {scans} | skipped: {skipped} | class_dist: {dict(dist)}")


if __name__ == "__main__":
    main()
