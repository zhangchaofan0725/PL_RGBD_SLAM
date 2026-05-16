#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


STATE_RANK = {
    "NOT_INITIALIZED": 0,
    "LOST": 1,
    "RECENTLY_LOST": 2,
    "OK": 3,
}


def parse_float(value: str) -> float | None:
    if value in {"", "NA"}:
        return None
    return float(value)


def parse_int(value: str) -> int:
    if value in {"", "NA"}:
        return 0
    return int(float(value))


def ratio(numerator: str, denominator: str) -> float | None:
    denom = parse_int(denominator)
    if denom <= 0:
        return None
    return parse_int(numerator) / float(denom)


def format_float(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.6f}"


def sequence_texture_label(sequence: str) -> str:
    if "notexture" in sequence:
        return "low_texture"
    return "textured_control"


def delta(lhs: float | None, rhs: float | None) -> float | None:
    if lhs is None or rhs is None:
        return None
    return lhs - rhs


def verdict(off_row: dict[str, str], on_row: dict[str, str]) -> str:
    off_complete = off_row["complete_tracking"] == "yes"
    on_complete = on_row["complete_tracking"] == "yes"
    if on_complete != off_complete:
        return "line_better_complete_tracking" if on_complete else "orb_better_complete_tracking"

    off_state = STATE_RANK.get(off_row["final_state"], -1)
    on_state = STATE_RANK.get(on_row["final_state"], -1)
    if on_state != off_state:
        return "line_better_final_state" if on_state > off_state else "orb_better_final_state"

    off_ok_ratio = ratio(off_row["ok_frames"], off_row["frame_limit"])
    on_ok_ratio = ratio(on_row["ok_frames"], on_row["frame_limit"])
    if off_ok_ratio is not None and on_ok_ratio is not None and abs(on_ok_ratio - off_ok_ratio) > 1e-9:
        return "line_better_ok_ratio" if on_ok_ratio > off_ok_ratio else "orb_better_ok_ratio"

    off_lost_ratio = ratio(off_row["lost_frames"], off_row["frame_limit"])
    on_lost_ratio = ratio(on_row["lost_frames"], on_row["frame_limit"])
    if off_lost_ratio is not None and on_lost_ratio is not None and abs(on_lost_ratio - off_lost_ratio) > 1e-9:
        return "line_better_lost_ratio" if on_lost_ratio < off_lost_ratio else "orb_better_lost_ratio"

    off_traj_ratio = ratio(off_row["trajectory_poses"], off_row["frame_limit"])
    on_traj_ratio = ratio(on_row["trajectory_poses"], on_row["frame_limit"])
    if off_traj_ratio is not None and on_traj_ratio is not None and abs(on_traj_ratio - off_traj_ratio) > 1e-9:
        return "line_better_trajectory_coverage" if on_traj_ratio > off_traj_ratio else "orb_better_trajectory_coverage"

    off_ate = parse_float(off_row["ate_rmse"])
    on_ate = parse_float(on_row["ate_rmse"])
    if off_ate is not None and on_ate is not None and abs(on_ate - off_ate) > 1e-9:
        return "line_better_ate" if on_ate < off_ate else "orb_better_ate"

    off_rpe = parse_float(off_row["rpe_rmse"])
    on_rpe = parse_float(on_row["rpe_rmse"])
    if off_rpe is not None and on_rpe is not None and abs(on_rpe - off_rpe) > 1e-9:
        return "line_better_rpe" if on_rpe < off_rpe else "orb_better_rpe"

    return "tie"


def build_markdown(rows: list[dict[str, str]]) -> str:
    lines = [
        "# TUM RGB-D Pair Summary",
        "",
        "| pair_id | tier | texture | sequence | frames | verdict | orb complete | line complete | orb ok_ratio | line ok_ratio | orb ATE | line ATE | line rgbd max |",
        "| --- | --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {pair_id} | {tier} | {texture_class} | {sequence} | {frame_limit} | {verdict} | "
            "{orb_complete_tracking} | {line_complete_tracking} | {orb_ok_ratio} | {line_ok_ratio} | "
            "{orb_ate_rmse} | {line_ate_rmse} | {line_max_line_rgbd_edges} |".format(**row)
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize orb-vs-line TUM benchmark pairs.")
    parser.add_argument("--summary", required=True, help="suite_summary.tsv path")
    parser.add_argument("--output-tsv", required=True, help="pair_summary.tsv output path")
    parser.add_argument("--output-md", required=True, help="pair_summary.md output path")
    args = parser.parse_args()

    summary_path = Path(args.summary)
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing suite summary: {summary_path}")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            pair_id = row.get("pair_id", "")
            if not pair_id:
                continue
            grouped[pair_id].append(row)

    fieldnames = [
        "pair_id",
        "tier",
        "texture_class",
        "sequence",
        "frame_limit",
        "orb_case_id",
        "line_case_id",
        "orb_complete_tracking",
        "line_complete_tracking",
        "orb_final_state",
        "line_final_state",
        "orb_ok_ratio",
        "line_ok_ratio",
        "delta_ok_ratio",
        "orb_lost_ratio",
        "line_lost_ratio",
        "delta_lost_ratio",
        "orb_traj_ratio",
        "line_traj_ratio",
        "delta_traj_ratio",
        "orb_ate_rmse",
        "line_ate_rmse",
        "delta_ate_rmse",
        "orb_rpe_rmse",
        "line_rpe_rmse",
        "delta_rpe_rmse",
        "orb_relocalizations",
        "line_relocalizations",
        "line_max_line_rgbd_edges",
        "line_track_line_frames",
        "line_track_line_inlier_frames",
        "verdict",
    ]

    rows_out: list[dict[str, str]] = []
    for pair_id, rows in sorted(grouped.items()):
        off_row = next((row for row in rows if row.get("line_mode") == "off"), None)
        on_row = next((row for row in rows if row.get("line_mode") == "on"), None)
        if off_row is None or on_row is None:
            continue

        orb_ok_ratio = ratio(off_row["ok_frames"], off_row["frame_limit"])
        line_ok_ratio = ratio(on_row["ok_frames"], on_row["frame_limit"])
        orb_lost_ratio = ratio(off_row["lost_frames"], off_row["frame_limit"])
        line_lost_ratio = ratio(on_row["lost_frames"], on_row["frame_limit"])
        orb_traj_ratio = ratio(off_row["trajectory_poses"], off_row["frame_limit"])
        line_traj_ratio = ratio(on_row["trajectory_poses"], on_row["frame_limit"])
        orb_ate = parse_float(off_row["ate_rmse"])
        line_ate = parse_float(on_row["ate_rmse"])
        orb_rpe = parse_float(off_row["rpe_rmse"])
        line_rpe = parse_float(on_row["rpe_rmse"])

        row_out = {
            "pair_id": pair_id,
            "tier": on_row["tier"],
            "texture_class": sequence_texture_label(on_row["sequence"]),
            "sequence": on_row["sequence"],
            "frame_limit": on_row["frame_limit"],
            "orb_case_id": off_row["case_id"],
            "line_case_id": on_row["case_id"],
            "orb_complete_tracking": off_row["complete_tracking"],
            "line_complete_tracking": on_row["complete_tracking"],
            "orb_final_state": off_row["final_state"],
            "line_final_state": on_row["final_state"],
            "orb_ok_ratio": format_float(orb_ok_ratio),
            "line_ok_ratio": format_float(line_ok_ratio),
            "delta_ok_ratio": format_float(delta(line_ok_ratio, orb_ok_ratio)),
            "orb_lost_ratio": format_float(orb_lost_ratio),
            "line_lost_ratio": format_float(line_lost_ratio),
            "delta_lost_ratio": format_float(delta(orb_lost_ratio, line_lost_ratio)),
            "orb_traj_ratio": format_float(orb_traj_ratio),
            "line_traj_ratio": format_float(line_traj_ratio),
            "delta_traj_ratio": format_float(delta(line_traj_ratio, orb_traj_ratio)),
            "orb_ate_rmse": format_float(orb_ate),
            "line_ate_rmse": format_float(line_ate),
            "delta_ate_rmse": format_float(delta(orb_ate, line_ate)),
            "orb_rpe_rmse": format_float(orb_rpe),
            "line_rpe_rmse": format_float(line_rpe),
            "delta_rpe_rmse": format_float(delta(orb_rpe, line_rpe)),
            "orb_relocalizations": off_row["relocalizations"],
            "line_relocalizations": on_row["relocalizations"],
            "line_max_line_rgbd_edges": on_row["max_line_rgbd_edges"],
            "line_track_line_frames": on_row["track_line_frames"],
            "line_track_line_inlier_frames": on_row["track_line_inlier_frames"],
            "verdict": verdict(off_row, on_row),
        }
        rows_out.append(row_out)

    output_tsv = Path(args.output_tsv)
    output_md = Path(args.output_md)
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)

    with output_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows_out)

    output_md.write_text(build_markdown(rows_out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
