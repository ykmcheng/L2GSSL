from __future__ import annotations

import argparse
import csv
from pathlib import Path

KEY_COLS = [
    "patient_id",
    "study_instance_uid",
    "series_instance_uid",
    "scan_id",
    "nodule_idx",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def row_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(str(row[col]) for col in KEY_COLS)


def malignancy_to_binary(value: float) -> int | None:
    """Map LIDC malignancy score to binary label.

    Scores <= 2.5 are benign, scores >= 3.5 are malignant, and the
    indeterminate interval (2.5, 3.5) is excluded by default.
    """
    value = float(value)
    if value <= 2.5:
        return 0
    if value >= 3.5:
        return 1
    return None


def rounded_mean(values: list[int]) -> int:
    # Match pandas/NumPy banker's rounding used by step3_create_split.py.
    return int(round(sum(values) / len(values)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create LIDC test CSV for leave-one-reader-out evaluation."
    )
    parser.add_argument(
        "--preprocessed-root",
        type=Path,
        default=Path(
            "/mnt/D/ykmchen/LIDC-IDRI/manifest-1600709154662/"
            "LIDC-IDRI/preprocessed"
        ),
        help="Directory containing annotation.csv and splits/split.csv.",
    )
    parser.add_argument(
        "--annotation-csv",
        type=Path,
        default=None,
        help="Override annotation.csv path.",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=None,
        help="Override split.csv path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("lidc_test_leave_one_reader_out_ge3.csv"),
        help="Output CSV path. One row = one held-out annotation.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Only use this LIDC fold. Set to -1 to keep all folds.",
    )
    parser.add_argument(
        "--min-readers",
        type=int,
        default=3,
        help="Minimum original annotation_num required before leave-one-out.",
    )
    parser.add_argument(
        "--include-reference-indeterminate",
        action="store_true",
        help="Keep rows where remaining-reader rounded reference malignancy is 3.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotation_csv = args.annotation_csv or args.preprocessed_root / "annotation.csv"
    split_csv = args.split_csv or args.preprocessed_root / "splits" / "split.csv"

    ann_rows = read_rows(annotation_csv)
    split_rows = read_rows(split_csv)

    test_rows = []
    for uid, row in enumerate(split_rows):
        is_requested_fold = args.fold < 0 or int(float(row.get("Fold", -1))) == args.fold
        if (
            is_requested_fold
            and row.get("Split") == "test"
            and int(float(row["annotation_num"])) >= args.min_readers
        ):
            out = dict(row)
            out["split_uid"] = str(uid)
            test_rows.append(out)

    test_by_key = {row_key(row): row for row in test_rows}
    anns_by_key: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in ann_rows:
        key = row_key(row)
        if key in test_by_key:
            anns_by_key.setdefault(key, []).append(row)

    output_rows = []
    skipped_ref_indeterminate = 0
    skipped_missing_annotations = 0

    for key, split_row in sorted(test_by_key.items()):
        annotations = sorted(
            anns_by_key.get(key, []),
            key=lambda r: int(float(r["annotation_idx"])),
        )
        if len(annotations) < args.min_readers:
            skipped_missing_annotations += 1
            continue

        all_malignancies = [int(float(row["malignancy"])) for row in annotations]
        for heldout in annotations:
            heldout_idx = int(float(heldout["annotation_idx"]))
            heldout_id = int(float(heldout["annotation_id"]))
            heldout_malignancy = int(float(heldout["malignancy"]))
            ref_values = [
                int(float(row["malignancy"]))
                for row in annotations
                if int(float(row["annotation_id"])) != heldout_id
            ]
            ref_mean = sum(ref_values) / len(ref_values)
            ref_round = rounded_mean(ref_values)
            ref_binary = malignancy_to_binary(ref_mean)

            if ref_binary is None and not args.include_reference_indeterminate:
                skipped_ref_indeterminate += 1
                continue

            output_row = dict(split_row)
            output_row.update(
                {
                    "loo_uid": str(len(output_rows)),
                    "split_uid": split_row["split_uid"],
                    "heldout_annotation_idx": str(heldout_idx),
                    "heldout_annotation_id": str(heldout_id),
                    "heldout_malignancy": str(heldout_malignancy),
                    "heldout_Malignant": "" if malignancy_to_binary(heldout_malignancy) is None else str(malignancy_to_binary(heldout_malignancy)),
                    "ref_reader_count": str(len(ref_values)),
                    "ref_malignancy_mean": f"{ref_mean:.6f}",
                    "ref_malignancy_round": str(ref_round),
                    "ref_Malignant": "" if ref_binary is None else str(ref_binary),
                    "ref_malignancies": ";".join(str(v) for v in ref_values),
                    "all_malignancies": ";".join(str(v) for v in all_malignancies),
                }
            )
            output_rows.append(output_row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(output_rows[0].keys()) if output_rows else []
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    n_nodules = len({row_key(row) for row in output_rows})
    print(f"annotation_csv={annotation_csv}")
    print(f"split_csv={split_csv}")
    print(f"fold={args.fold if args.fold >= 0 else 'all'}")
    print(f"min_readers={args.min_readers}")
    print(f"conditioned_test_nodules_before_loo={len(test_rows)}")
    print(f"leave_one_out_rows={len(output_rows)}")
    print(f"leave_one_out_nodules_after_reference_filter={n_nodules}")
    print(f"skipped_ref_indeterminate_rows={skipped_ref_indeterminate}")
    print(f"skipped_missing_annotation_nodules={skipped_missing_annotations}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
