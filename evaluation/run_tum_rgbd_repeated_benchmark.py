#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys
from statistics import median

DEFAULT_PAIR_IDS = [
    "lowtex_fr3_nstr_tex_near_240",
    "lowtex_fr3_nstr_tex_far_240",
]

STATE_RANK = {
    "NOT_INITIALIZED": 0,
    "LOST": 1,
    "RECENTLY_LOST": 2,
    "OK": 3,
}

CASE_FIELDS = [
    "case_id",
    "tier",
    "sequence_rel",
    "association_rel",
    "settings_rel",
    "frame_limit",
    "line_mode",
    "sleep_mode",
    "post_wait_ms",
    "pair_id",
]


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent

    parser = argparse.ArgumentParser(description="Run repeated TUM RGB-D benchmark pairs and aggregate the results.")
    parser.add_argument("--artifact-root", required=True, help="Output directory for repeat runs and aggregate summaries.")
    parser.add_argument(
        "--repeat-count",
        type=int,
        default=5,
        help="Number of repeated runs per selected pair set. Default: 5.",
    )
    parser.add_argument(
        "--pair-ids",
        default=",".join(DEFAULT_PAIR_IDS),
        help="Comma-separated pair_id list to run. Default: the two low-texture benchmark pairs.",
    )
    parser.add_argument(
        "--case-file",
        default=str(script_dir / "tum_rgbd_cases.tsv"),
        help="Case definition file. Default: evaluation/tum_rgbd_cases.tsv.",
    )
    parser.add_argument(
        "--dataset-root",
        default=str(repo_root / "../../datasets/tum_rgbd/sequences"),
        help="Dataset root passed through to run_tum_rgbd_suite.sh.",
    )
    parser.add_argument(
        "--build-dir",
        default=str(repo_root / "build_step9"),
        help="Build directory passed through to run_tum_rgbd_suite.sh.",
    )
    parser.add_argument(
        "--tiers",
        default="benchmark",
        help="Comma-separated tier list passed through to run_tum_rgbd_suite.sh. Default: benchmark.",
    )
    parser.add_argument(
        "--vocab",
        default=str(repo_root / "Vocabulary/ORBvoc.txt"),
        help="Vocabulary path passed through to run_tum_rgbd_suite.sh.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip configure/build for every repeat and reuse existing binaries.",
    )
    return parser.parse_args()


def parse_float(value: str) -> float | None:
    if value in {"", "NA"}:
        return None
    return float(value)


def parse_int(value: str) -> int:
    if value in {"", "NA"}:
        return 0
    return int(float(value))


def summarize(values: list[float]) -> tuple[float | None, float | None, float | None, int]:
    if not values:
        return None, None, None, 0
    return median(values), min(values), max(values), len(values)


def format_number(value: float | None, *, integer: bool = False) -> str:
    if value is None:
        return "NA"
    if integer or abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6f}"


def format_counter(counter: Counter[str]) -> str:
    if not counter:
        return "NA"
    ordered = sorted(counter, key=lambda key: (-counter[key], -STATE_RANK.get(key, -1), key))
    return ",".join(f"{key}:{counter[key]}" for key in ordered)


def format_range(med: str, low: str, high: str) -> str:
    if med == "NA":
        return "NA"
    return f"{med}[{low},{high}]"


def read_case_rows(case_file: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with case_file.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) != len(CASE_FIELDS):
                raise ValueError(f"Unexpected case row format in {case_file}: {raw_line.rstrip()}")
            rows.append(dict(zip(CASE_FIELDS, parts)))
    return rows


def write_case_rows(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write("|".join(row[field] for field in CASE_FIELDS) + "\n")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="	"))


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="	")
        writer.writeheader()
        writer.writerows(rows)


def ratio(row: dict[str, str], numerator_key: str, denominator_key: str) -> float | None:
    denominator = parse_int(row.get(denominator_key, "0"))
    if denominator <= 0:
        return None
    return parse_int(row.get(numerator_key, "0")) / float(denominator)


def summarize_mode_rows(rows: list[dict[str, str]]) -> dict[str, object]:
    state_counts = Counter(row.get("final_state", "NA") for row in rows)
    ok_ratio = [value for row in rows if (value := ratio(row, "ok_frames", "frame_limit")) is not None]
    traj_ratio = [value for row in rows if (value := ratio(row, "trajectory_poses", "frame_limit")) is not None]
    recently_lost = [float(parse_int(row.get("recently_lost_frames", "0"))) for row in rows]
    relocalizations = [float(parse_int(row.get("relocalizations", "0"))) for row in rows]
    ate = [value for row in rows if (value := parse_float(row.get("ate_rmse", "NA"))) is not None]
    rpe = [value for row in rows if (value := parse_float(row.get("rpe_rmse", "NA"))) is not None]
    wall = [value for row in rows if (value := parse_float(row.get("wall_s", "NA"))) is not None]
    return {
        "complete_runs": sum(row.get("complete_tracking") == "yes" for row in rows),
        "state_counts": state_counts,
        "ok_ratio": summarize(ok_ratio),
        "traj_ratio": summarize(traj_ratio),
        "recently_lost": summarize(recently_lost),
        "relocalizations": summarize(relocalizations),
        "ate": summarize(ate),
        "rpe": summarize(rpe),
        "wall": summarize(wall),
    }


def summarize_pair_deltas(repeat_rows: dict[str, dict[str, dict[str, str]]]) -> dict[str, tuple[float | None, float | None, float | None, int]]:
    delta_values: dict[str, list[float]] = defaultdict(list)
    for mode_rows in repeat_rows.values():
        off_row = mode_rows.get("off")
        on_row = mode_rows.get("on")
        if off_row is None or on_row is None:
            continue

        ok_off = ratio(off_row, "ok_frames", "frame_limit")
        ok_on = ratio(on_row, "ok_frames", "frame_limit")
        if ok_off is not None and ok_on is not None:
            delta_values["ok_ratio"].append(ok_on - ok_off)

        traj_off = ratio(off_row, "trajectory_poses", "frame_limit")
        traj_on = ratio(on_row, "trajectory_poses", "frame_limit")
        if traj_off is not None and traj_on is not None:
            delta_values["traj_ratio"].append(traj_on - traj_off)

        delta_values["recently_lost"].append(
            float(parse_int(off_row.get("recently_lost_frames", "0")) - parse_int(on_row.get("recently_lost_frames", "0")))
        )
        delta_values["relocalizations"].append(
            float(parse_int(off_row.get("relocalizations", "0")) - parse_int(on_row.get("relocalizations", "0")))
        )

        ate_off = parse_float(off_row.get("ate_rmse", "NA"))
        ate_on = parse_float(on_row.get("ate_rmse", "NA"))
        if ate_off is not None and ate_on is not None:
            delta_values["ate"].append(ate_off - ate_on)

        rpe_off = parse_float(off_row.get("rpe_rmse", "NA"))
        rpe_on = parse_float(on_row.get("rpe_rmse", "NA"))
        if rpe_off is not None and rpe_on is not None:
            delta_values["rpe"].append(rpe_off - rpe_on)

        wall_off = parse_float(off_row.get("wall_s", "NA"))
        wall_on = parse_float(on_row.get("wall_s", "NA"))
        if wall_off is not None and wall_on is not None:
            delta_values["wall"].append(wall_off - wall_on)

    return {key: summarize(values) for key, values in delta_values.items()}


def build_markdown(rows: list[dict[str, str]]) -> str:
    lines = [
        "# TUM RGB-D Repeated Pair Summary",
        "",
        "| pair_id | repeats | orb states | line states | orb ok_ratio med[min,max] | line ok_ratio med[min,max] | delta_ATE med | delta_wall med | line better | orb better | tie | verdict mode |",
        "| --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {pair_id} | {repeat_count} | {orb_final_states} | {line_final_states} | {orb_ok_ratio_range} | {line_ok_ratio_range} | {delta_ate_rmse_median} | {delta_wall_s_median} | {line_better_runs} | {orb_better_runs} | {tie_runs} | {verdict_mode} |".format(
                **row
            )
        )
    return "\n".join(lines) + "\n"


def run_repeat_suite(
    run_script: Path,
    repeat_dir: Path,
    selected_case_file: Path,
    args: argparse.Namespace,
    repeat_index: int,
) -> None:
    command = [
        "bash",
        str(run_script),
        "--artifact-root",
        str(repeat_dir),
        "--case-file",
        str(selected_case_file),
        "--dataset-root",
        str(args.dataset_root),
        "--build-dir",
        str(args.build_dir),
        "--tiers",
        args.tiers,
        "--vocab",
        str(args.vocab),
    ]
    if args.skip_build or repeat_index > 1:
        command.append("--skip-build")

    print(f"[REPEAT] Running repeat_{repeat_index:02d}")
    subprocess.run(command, check=True)


def main() -> int:
    args = parse_args()
    artifact_root = Path(args.artifact_root).resolve()
    script_dir = Path(__file__).resolve().parent
    run_script = script_dir / "run_tum_rgbd_suite.sh"
    case_file = Path(args.case_file).resolve()

    if args.repeat_count <= 0:
        raise ValueError("--repeat-count must be positive")
    if not run_script.is_file():
        raise FileNotFoundError(f"Missing run script: {run_script}")
    if not case_file.is_file():
        raise FileNotFoundError(f"Missing case file: {case_file}")

    selected_pair_ids = [pair_id.strip() for pair_id in args.pair_ids.split(",") if pair_id.strip()]
    if not selected_pair_ids:
        raise ValueError("--pair-ids selected no pairs")

    case_rows = read_case_rows(case_file)
    selected_rows = [row for row in case_rows if row.get("pair_id") in selected_pair_ids]
    if not selected_rows:
        raise ValueError(f"No cases matched pair ids: {selected_pair_ids}")

    artifact_root.mkdir(parents=True, exist_ok=True)
    selected_case_file = artifact_root / "selected_cases.tsv"
    write_case_rows(selected_rows, selected_case_file)

    suite_rows_all: list[dict[str, str]] = []
    pair_rows_all: list[dict[str, str]] = []
    repeats_root = artifact_root / "repeats"
    repeats_root.mkdir(parents=True, exist_ok=True)

    for repeat_index in range(1, args.repeat_count + 1):
        repeat_label = f"repeat_{repeat_index:02d}"
        repeat_dir = repeats_root / repeat_label
        run_repeat_suite(run_script, repeat_dir, selected_case_file, args, repeat_index)

        repeat_suite_rows = read_tsv(repeat_dir / "suite_summary.tsv")
        repeat_pair_rows = read_tsv(repeat_dir / "pair_summary.tsv")

        for row in repeat_suite_rows:
            annotated = {"repeat_index": str(repeat_index), "repeat_label": repeat_label}
            annotated.update(row)
            suite_rows_all.append(annotated)
        for row in repeat_pair_rows:
            annotated = {"repeat_index": str(repeat_index), "repeat_label": repeat_label}
            annotated.update(row)
            pair_rows_all.append(annotated)

    if not suite_rows_all:
        raise RuntimeError("No suite rows collected from repeated runs")

    suite_fieldnames = ["repeat_index", "repeat_label"] + [
        field for field in suite_rows_all[0].keys() if field not in {"repeat_index", "repeat_label"}
    ]
    pair_fieldnames = ["repeat_index", "repeat_label"] + [
        field for field in pair_rows_all[0].keys() if field not in {"repeat_index", "repeat_label"}
    ] if pair_rows_all else ["repeat_index", "repeat_label"]

    write_tsv(artifact_root / "repeated_suite_summary.tsv", suite_fieldnames, suite_rows_all)
    if pair_rows_all:
        write_tsv(artifact_root / "repeated_pair_summary.tsv", pair_fieldnames, pair_rows_all)

    suite_by_pair: dict[str, list[dict[str, str]]] = defaultdict(list)
    pair_summary_by_pair: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in suite_rows_all:
        suite_by_pair[row.get("pair_id", "")].append(row)
    for row in pair_rows_all:
        pair_summary_by_pair[row.get("pair_id", "")].append(row)

    aggregate_rows: list[dict[str, str]] = []
    for pair_id in sorted(suite_by_pair):
        pair_suite_rows = suite_by_pair[pair_id]
        repeat_rows: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
        for row in pair_suite_rows:
            repeat_rows[row["repeat_label"]][row.get("line_mode", "")] = row

        orb_rows = [mode_rows["off"] for mode_rows in repeat_rows.values() if "off" in mode_rows]
        line_rows = [mode_rows["on"] for mode_rows in repeat_rows.values() if "on" in mode_rows]
        meta_row = line_rows[0] if line_rows else orb_rows[0]
        orb_stats = summarize_mode_rows(orb_rows)
        line_stats = summarize_mode_rows(line_rows)
        delta_stats = summarize_pair_deltas(repeat_rows)
        verdict_counts = Counter(row.get("verdict", "NA") for row in pair_summary_by_pair.get(pair_id, []))
        line_better_runs = sum(count for verdict, count in verdict_counts.items() if verdict.startswith("line_better"))
        orb_better_runs = sum(count for verdict, count in verdict_counts.items() if verdict.startswith("orb_better"))
        tie_runs = verdict_counts.get("tie", 0)
        verdict_mode = "NA"
        if verdict_counts:
            verdict_mode = sorted(verdict_counts, key=lambda key: (-verdict_counts[key], key))[0]

        orb_ok_med, orb_ok_min, orb_ok_max, _ = orb_stats["ok_ratio"]
        line_ok_med, line_ok_min, line_ok_max, _ = line_stats["ok_ratio"]
        orb_recent_med, orb_recent_min, orb_recent_max, _ = orb_stats["recently_lost"]
        line_recent_med, line_recent_min, line_recent_max, _ = line_stats["recently_lost"]
        orb_reloc_med, orb_reloc_min, orb_reloc_max, _ = orb_stats["relocalizations"]
        line_reloc_med, line_reloc_min, line_reloc_max, _ = line_stats["relocalizations"]
        orb_traj_med, orb_traj_min, orb_traj_max, _ = orb_stats["traj_ratio"]
        line_traj_med, line_traj_min, line_traj_max, _ = line_stats["traj_ratio"]
        orb_ate_med, orb_ate_min, orb_ate_max, orb_ate_valid = orb_stats["ate"]
        line_ate_med, line_ate_min, line_ate_max, line_ate_valid = line_stats["ate"]
        orb_rpe_med, orb_rpe_min, orb_rpe_max, orb_rpe_valid = orb_stats["rpe"]
        line_rpe_med, line_rpe_min, line_rpe_max, line_rpe_valid = line_stats["rpe"]
        orb_wall_med, orb_wall_min, orb_wall_max, _ = orb_stats["wall"]
        line_wall_med, line_wall_min, line_wall_max, _ = line_stats["wall"]

        delta_recent_med, delta_recent_min, delta_recent_max, _ = delta_stats.get("recently_lost", (None, None, None, 0))
        delta_reloc_med, delta_reloc_min, delta_reloc_max, _ = delta_stats.get("relocalizations", (None, None, None, 0))
        delta_ok_med, delta_ok_min, delta_ok_max, _ = delta_stats.get("ok_ratio", (None, None, None, 0))
        delta_traj_med, delta_traj_min, delta_traj_max, _ = delta_stats.get("traj_ratio", (None, None, None, 0))
        delta_ate_med, delta_ate_min, delta_ate_max, delta_ate_valid = delta_stats.get("ate", (None, None, None, 0))
        delta_rpe_med, delta_rpe_min, delta_rpe_max, delta_rpe_valid = delta_stats.get("rpe", (None, None, None, 0))
        delta_wall_med, delta_wall_min, delta_wall_max, _ = delta_stats.get("wall", (None, None, None, 0))

        row = {
            "pair_id": pair_id,
            "tier": meta_row.get("tier", ""),
            "texture_class": meta_row.get("texture_class", "low_texture" if "notexture" in meta_row.get("sequence", "") else "textured_control"),
            "sequence": meta_row.get("sequence", ""),
            "frame_limit": meta_row.get("frame_limit", ""),
            "repeat_count": str(args.repeat_count),
            "orb_complete_runs": str(orb_stats["complete_runs"]),
            "line_complete_runs": str(line_stats["complete_runs"]),
            "orb_final_states": format_counter(orb_stats["state_counts"]),
            "line_final_states": format_counter(line_stats["state_counts"]),
            "orb_recently_lost_median": format_number(orb_recent_med, integer=True),
            "orb_recently_lost_min": format_number(orb_recent_min, integer=True),
            "orb_recently_lost_max": format_number(orb_recent_max, integer=True),
            "line_recently_lost_median": format_number(line_recent_med, integer=True),
            "line_recently_lost_min": format_number(line_recent_min, integer=True),
            "line_recently_lost_max": format_number(line_recent_max, integer=True),
            "delta_recently_lost_median": format_number(delta_recent_med, integer=True),
            "delta_recently_lost_min": format_number(delta_recent_min, integer=True),
            "delta_recently_lost_max": format_number(delta_recent_max, integer=True),
            "orb_relocalizations_median": format_number(orb_reloc_med, integer=True),
            "orb_relocalizations_min": format_number(orb_reloc_min, integer=True),
            "orb_relocalizations_max": format_number(orb_reloc_max, integer=True),
            "line_relocalizations_median": format_number(line_reloc_med, integer=True),
            "line_relocalizations_min": format_number(line_reloc_min, integer=True),
            "line_relocalizations_max": format_number(line_reloc_max, integer=True),
            "delta_relocalizations_median": format_number(delta_reloc_med, integer=True),
            "delta_relocalizations_min": format_number(delta_reloc_min, integer=True),
            "delta_relocalizations_max": format_number(delta_reloc_max, integer=True),
            "orb_ok_ratio_median": format_number(orb_ok_med),
            "orb_ok_ratio_min": format_number(orb_ok_min),
            "orb_ok_ratio_max": format_number(orb_ok_max),
            "line_ok_ratio_median": format_number(line_ok_med),
            "line_ok_ratio_min": format_number(line_ok_min),
            "line_ok_ratio_max": format_number(line_ok_max),
            "delta_ok_ratio_median": format_number(delta_ok_med),
            "delta_ok_ratio_min": format_number(delta_ok_min),
            "delta_ok_ratio_max": format_number(delta_ok_max),
            "orb_traj_ratio_median": format_number(orb_traj_med),
            "orb_traj_ratio_min": format_number(orb_traj_min),
            "orb_traj_ratio_max": format_number(orb_traj_max),
            "line_traj_ratio_median": format_number(line_traj_med),
            "line_traj_ratio_min": format_number(line_traj_min),
            "line_traj_ratio_max": format_number(line_traj_max),
            "delta_traj_ratio_median": format_number(delta_traj_med),
            "delta_traj_ratio_min": format_number(delta_traj_min),
            "delta_traj_ratio_max": format_number(delta_traj_max),
            "orb_ate_rmse_median": format_number(orb_ate_med),
            "orb_ate_rmse_min": format_number(orb_ate_min),
            "orb_ate_rmse_max": format_number(orb_ate_max),
            "orb_ate_valid_runs": str(orb_ate_valid),
            "line_ate_rmse_median": format_number(line_ate_med),
            "line_ate_rmse_min": format_number(line_ate_min),
            "line_ate_rmse_max": format_number(line_ate_max),
            "line_ate_valid_runs": str(line_ate_valid),
            "delta_ate_rmse_median": format_number(delta_ate_med),
            "delta_ate_rmse_min": format_number(delta_ate_min),
            "delta_ate_rmse_max": format_number(delta_ate_max),
            "delta_ate_valid_runs": str(delta_ate_valid),
            "orb_rpe_rmse_median": format_number(orb_rpe_med),
            "orb_rpe_rmse_min": format_number(orb_rpe_min),
            "orb_rpe_rmse_max": format_number(orb_rpe_max),
            "orb_rpe_valid_runs": str(orb_rpe_valid),
            "line_rpe_rmse_median": format_number(line_rpe_med),
            "line_rpe_rmse_min": format_number(line_rpe_min),
            "line_rpe_rmse_max": format_number(line_rpe_max),
            "line_rpe_valid_runs": str(line_rpe_valid),
            "delta_rpe_rmse_median": format_number(delta_rpe_med),
            "delta_rpe_rmse_min": format_number(delta_rpe_min),
            "delta_rpe_rmse_max": format_number(delta_rpe_max),
            "delta_rpe_valid_runs": str(delta_rpe_valid),
            "orb_wall_s_median": format_number(orb_wall_med),
            "orb_wall_s_min": format_number(orb_wall_min),
            "orb_wall_s_max": format_number(orb_wall_max),
            "line_wall_s_median": format_number(line_wall_med),
            "line_wall_s_min": format_number(line_wall_min),
            "line_wall_s_max": format_number(line_wall_max),
            "delta_wall_s_median": format_number(delta_wall_med),
            "delta_wall_s_min": format_number(delta_wall_min),
            "delta_wall_s_max": format_number(delta_wall_max),
            "line_better_runs": str(line_better_runs),
            "orb_better_runs": str(orb_better_runs),
            "tie_runs": str(tie_runs),
            "verdict_mode": verdict_mode,
        }
        row["orb_ok_ratio_range"] = format_range(row["orb_ok_ratio_median"], row["orb_ok_ratio_min"], row["orb_ok_ratio_max"])
        row["line_ok_ratio_range"] = format_range(row["line_ok_ratio_median"], row["line_ok_ratio_min"], row["line_ok_ratio_max"])
        aggregate_rows.append(row)

    if not aggregate_rows:
        raise RuntimeError("No aggregate rows produced from repeated runs")

    aggregate_fieldnames = [
        "pair_id",
        "tier",
        "texture_class",
        "sequence",
        "frame_limit",
        "repeat_count",
        "orb_complete_runs",
        "line_complete_runs",
        "orb_final_states",
        "line_final_states",
        "orb_recently_lost_median",
        "orb_recently_lost_min",
        "orb_recently_lost_max",
        "line_recently_lost_median",
        "line_recently_lost_min",
        "line_recently_lost_max",
        "delta_recently_lost_median",
        "delta_recently_lost_min",
        "delta_recently_lost_max",
        "orb_relocalizations_median",
        "orb_relocalizations_min",
        "orb_relocalizations_max",
        "line_relocalizations_median",
        "line_relocalizations_min",
        "line_relocalizations_max",
        "delta_relocalizations_median",
        "delta_relocalizations_min",
        "delta_relocalizations_max",
        "orb_ok_ratio_median",
        "orb_ok_ratio_min",
        "orb_ok_ratio_max",
        "line_ok_ratio_median",
        "line_ok_ratio_min",
        "line_ok_ratio_max",
        "orb_ok_ratio_range",
        "line_ok_ratio_range",
        "delta_ok_ratio_median",
        "delta_ok_ratio_min",
        "delta_ok_ratio_max",
        "orb_traj_ratio_median",
        "orb_traj_ratio_min",
        "orb_traj_ratio_max",
        "line_traj_ratio_median",
        "line_traj_ratio_min",
        "line_traj_ratio_max",
        "delta_traj_ratio_median",
        "delta_traj_ratio_min",
        "delta_traj_ratio_max",
        "orb_ate_rmse_median",
        "orb_ate_rmse_min",
        "orb_ate_rmse_max",
        "orb_ate_valid_runs",
        "line_ate_rmse_median",
        "line_ate_rmse_min",
        "line_ate_rmse_max",
        "line_ate_valid_runs",
        "delta_ate_rmse_median",
        "delta_ate_rmse_min",
        "delta_ate_rmse_max",
        "delta_ate_valid_runs",
        "orb_rpe_rmse_median",
        "orb_rpe_rmse_min",
        "orb_rpe_rmse_max",
        "orb_rpe_valid_runs",
        "line_rpe_rmse_median",
        "line_rpe_rmse_min",
        "line_rpe_rmse_max",
        "line_rpe_valid_runs",
        "delta_rpe_rmse_median",
        "delta_rpe_rmse_min",
        "delta_rpe_rmse_max",
        "delta_rpe_valid_runs",
        "orb_wall_s_median",
        "orb_wall_s_min",
        "orb_wall_s_max",
        "line_wall_s_median",
        "line_wall_s_min",
        "line_wall_s_max",
        "delta_wall_s_median",
        "delta_wall_s_min",
        "delta_wall_s_max",
        "line_better_runs",
        "orb_better_runs",
        "tie_runs",
        "verdict_mode",
    ]

    write_tsv(artifact_root / "repeated_pair_aggregate.tsv", aggregate_fieldnames, aggregate_rows)
    (artifact_root / "repeated_pair_aggregate.md").write_text(build_markdown(aggregate_rows), encoding="utf-8")

    print(f"[REPEAT] Wrote {artifact_root / 'selected_cases.tsv'}")
    print(f"[REPEAT] Wrote {artifact_root / 'repeated_suite_summary.tsv'}")
    if pair_rows_all:
        print(f"[REPEAT] Wrote {artifact_root / 'repeated_pair_summary.tsv'}")
    print(f"[REPEAT] Wrote {artifact_root / 'repeated_pair_aggregate.tsv'}")
    print(f"[REPEAT] Wrote {artifact_root / 'repeated_pair_aggregate.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
