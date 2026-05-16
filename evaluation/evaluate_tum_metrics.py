#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def read_trajectory(path: Path) -> dict[float, list[float]]:
    trajectory: dict[float, list[float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            parts = raw.replace(",", " ").replace("\t", " ").split()
            if len(parts) < 4:
                continue
            stamp = float(parts[0])
            trajectory[stamp] = [float(value) for value in parts[1:]]
    return trajectory


def associate(
    first: dict[float, list[float]],
    second: dict[float, list[float]],
    offset: float,
    max_difference: float,
) -> list[tuple[float, float]]:
    candidates: list[tuple[float, float, float]] = []
    for first_stamp in first.keys():
        for second_stamp in second.keys():
            diff = abs(first_stamp - (second_stamp + offset))
            if diff < max_difference:
                candidates.append((diff, first_stamp, second_stamp))

    matches: list[tuple[float, float]] = []
    used_first: set[float] = set()
    used_second: set[float] = set()
    for _, first_stamp, second_stamp in sorted(candidates):
        if first_stamp in used_first or second_stamp in used_second:
            continue
        used_first.add(first_stamp)
        used_second.add(second_stamp)
        matches.append((first_stamp, second_stamp))

    matches.sort()
    return matches


def horn_align(
    model_xyz: np.matrix,
    data_xyz: np.matrix,
) -> tuple[np.matrix, np.matrix, np.ndarray, np.matrix, np.ndarray, float]:
    np.set_printoptions(precision=3, suppress=True)

    model_centered = model_xyz - model_xyz.mean(1)
    data_centered = data_xyz - data_xyz.mean(1)

    w_matrix = np.zeros((3, 3))
    for column in range(model_xyz.shape[1]):
        w_matrix += np.outer(model_centered[:, column], data_centered[:, column])

    u_matrix, _, vh_matrix = np.linalg.linalg.svd(w_matrix.transpose())
    s_matrix = np.matrix(np.identity(3))
    if np.linalg.det(u_matrix) * np.linalg.det(vh_matrix) < 0:
        s_matrix[2, 2] = -1
    rotation = u_matrix * s_matrix * vh_matrix

    rotated_model = rotation * model_centered
    dots = 0.0
    norms = 0.0
    for column in range(data_centered.shape[1]):
        dots += np.dot(data_centered[:, column].transpose(), rotated_model[:, column])
        norm_value = np.linalg.norm(model_centered[:, column])
        norms += norm_value * norm_value

    scale = float(dots / norms)

    translation_scaled = data_xyz.mean(1) - scale * rotation * model_xyz.mean(1)
    translation = data_xyz.mean(1) - rotation * model_xyz.mean(1)

    aligned_scaled = scale * rotation * model_xyz + translation_scaled
    aligned = rotation * model_xyz + translation

    error_scaled = aligned_scaled - data_xyz
    error = aligned - data_xyz

    translational_error_scaled = np.sqrt(
        np.sum(np.multiply(error_scaled, error_scaled), 0)
    ).A[0]
    translational_error = np.sqrt(np.sum(np.multiply(error, error), 0)).A[0]

    return (
        rotation,
        translation_scaled,
        translational_error_scaled,
        translation,
        translational_error,
        scale,
    )


def compute_stats(errors: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(np.dot(errors, errors) / len(errors))),
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "std": float(np.std(errors)),
        "min": float(np.min(errors)),
        "max": float(np.max(errors)),
    }


def compute_translational_rpe(
    gt_xyz: np.matrix,
    estimated_aligned_xyz: np.matrix,
) -> tuple[int, dict[str, float] | None]:
    pair_count = gt_xyz.shape[1]
    if pair_count < 2:
        return 0, None

    errors = []
    for index in range(pair_count - 1):
        gt_delta = gt_xyz[:, index + 1] - gt_xyz[:, index]
        estimated_delta = (
            estimated_aligned_xyz[:, index + 1] - estimated_aligned_xyz[:, index]
        )
        errors.append(float(np.linalg.norm(estimated_delta - gt_delta)))

    if not errors:
        return 0, None

    error_array = np.asarray(errors, dtype=float)
    return len(errors), compute_stats(error_array)


def write_aligned_trajectory(
    stamps: list[float],
    values: list[list[float]],
    rotation: np.matrix,
    translation: np.matrix,
    output_path: Path,
) -> None:
    xyz_full = np.matrix([[float(v) for v in row[0:3]] for row in values]).transpose()
    aligned_xyz = rotation * xyz_full + translation

    lines = []
    for index, stamp in enumerate(stamps):
        x_val, y_val, z_val = aligned_xyz[:, index].A1.tolist()
        suffix = values[index][3:]
        fields = [f"{stamp:.6f}", f"{x_val:.9f}", f"{y_val:.9f}", f"{z_val:.9f}"]
        fields.extend(f"{value:.9f}" for value in suffix)
        lines.append(" ".join(fields))

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_associations(
    matches: list[tuple[float, float]],
    gt_xyz: np.matrix,
    estimated_aligned_xyz: np.matrix,
    output_path: Path,
) -> None:
    lines = []
    for (gt_stamp, estimated_stamp), gt_point, estimated_point in zip(
        matches,
        gt_xyz.transpose().A,
        estimated_aligned_xyz.transpose().A,
    ):
        lines.append(
            (
                f"{gt_stamp:.6f} {gt_point[0]:.9f} {gt_point[1]:.9f} {gt_point[2]:.9f} "
                f"{estimated_stamp:.6f} {estimated_point[0]:.9f} "
                f"{estimated_point[1]:.9f} {estimated_point[2]:.9f}"
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def emit_value(key: str, value: str) -> None:
    print(f"{key}={value}")


def emit_float(key: str, value: float | None) -> None:
    if value is None:
        emit_value(key, "NA")
    else:
        emit_value(key, f"{value:.9f}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate TUM trajectories with rigid-alignment ATE and translational RPE."
    )
    parser.add_argument("--groundtruth", required=True, help="Groundtruth trajectory path.")
    parser.add_argument("--estimated", required=True, help="Estimated trajectory path.")
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--max-difference", type=float, default=0.02)
    parser.add_argument("--save-aligned", help="Optional aligned estimated trajectory output.")
    parser.add_argument(
        "--save-associations",
        help="Optional matched groundtruth/aligned-estimated association output.",
    )
    args = parser.parse_args()

    gt_path = Path(args.groundtruth)
    estimated_path = Path(args.estimated)
    if not gt_path.is_file():
        emit_value("status", "missing_groundtruth")
        return 2
    if not estimated_path.is_file():
        emit_value("status", "missing_estimated")
        return 2

    gt_data = read_trajectory(gt_path)
    estimated_data = read_trajectory(estimated_path)
    if len(gt_data) < 2 or len(estimated_data) < 2:
        emit_value("status", "insufficient_input")
        return 3

    matches = associate(gt_data, estimated_data, args.offset, args.max_difference)
    if len(matches) < 2:
        emit_value("status", "insufficient_matches")
        emit_value("pose_pairs", str(len(matches)))
        return 4

    gt_xyz = np.matrix(
        [[float(value) for value in gt_data[gt_stamp][0:3]] for gt_stamp, _ in matches]
    ).transpose()
    estimated_xyz = np.matrix(
        [
            [float(value) for value in estimated_data[estimated_stamp][0:3]]
            for _, estimated_stamp in matches
        ]
    ).transpose()

    (
        rotation,
        _translation_scaled,
        ate_scaled_errors,
        translation,
        ate_errors,
        scale,
    ) = horn_align(estimated_xyz, gt_xyz)

    estimated_aligned_xyz = rotation * estimated_xyz + translation
    ate_stats = compute_stats(ate_errors)
    ate_scaled_stats = compute_stats(ate_scaled_errors)
    rpe_pairs, rpe_stats = compute_translational_rpe(gt_xyz, estimated_aligned_xyz)

    emit_value("status", "ok")
    emit_value("pose_pairs", str(len(matches)))
    emit_float("ate_rmse", ate_stats["rmse"])
    emit_float("ate_mean", ate_stats["mean"])
    emit_float("ate_median", ate_stats["median"])
    emit_float("ate_std", ate_stats["std"])
    emit_float("ate_min", ate_stats["min"])
    emit_float("ate_max", ate_stats["max"])
    emit_float("ate_scale", scale)
    emit_float("ate_scaled_rmse", ate_scaled_stats["rmse"])
    emit_value("rpe_pairs", str(rpe_pairs))
    if rpe_stats is None:
        emit_float("rpe_rmse", None)
        emit_float("rpe_mean", None)
        emit_float("rpe_median", None)
        emit_float("rpe_std", None)
        emit_float("rpe_min", None)
        emit_float("rpe_max", None)
    else:
        emit_float("rpe_rmse", rpe_stats["rmse"])
        emit_float("rpe_mean", rpe_stats["mean"])
        emit_float("rpe_median", rpe_stats["median"])
        emit_float("rpe_std", rpe_stats["std"])
        emit_float("rpe_min", rpe_stats["min"])
        emit_float("rpe_max", rpe_stats["max"])

    if args.save_aligned:
        estimated_items = sorted(estimated_data.items())
        stamps = [stamp for stamp, _ in estimated_items]
        values = [values for _, values in estimated_items]
        write_aligned_trajectory(
            stamps,
            values,
            rotation,
            translation,
            Path(args.save_aligned),
        )

    if args.save_associations:
        write_associations(
            matches,
            gt_xyz,
            estimated_aligned_xyz,
            Path(args.save_associations),
        )

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # pragma: no cover
        emit_value("status", "error")
        print(str(exc), file=sys.stderr)
        sys.exit(5)
