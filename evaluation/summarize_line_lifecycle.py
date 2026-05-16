#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


PREFIX_TO_EVENT = {
    "[LineLifecycleTrack]": "track",
    "[MapLineKF]": "mapline_kf",
    "[LineLifecycleLM]": "line_lm",
    "[LocalMapLines]": "local_map_lines",
}

EVENT_COLUMN_ORDER = [
    "event_type",
    "stage",
    "frame",
    "kf",
    "state",
    "need_new_kf",
    "create_kf",
    "matched_before",
    "unique_before",
    "observed_before",
    "volatile_before",
    "outlier_before",
    "bad_before",
    "vo_cleared",
    "temporal_deleted",
    "matched_after",
    "unique_after",
    "observed_after",
    "volatile_after",
    "outlier_after",
    "matched",
    "unique",
    "observed",
    "volatile",
    "outlier",
    "bad",
    "local_map",
    "carried_slots",
    "carried_unique",
    "carried_observed",
    "carried_volatile",
    "carried_outlier_slots",
    "considered",
    "new_from_empty",
    "recreate_low_obs",
    "unproject_fail",
    "new",
    "reused",
    "frame_unique_after",
    "frame_observed_after",
    "frame_volatile_after",
    "obs",
    "total",
    "matched_slots",
    "unique_lines",
    "seeded_unique",
    "reused_unique",
    "add_obs",
    "seeded_recent",
    "null_slots",
    "bad_slots",
    "recent_before",
    "recent_after",
    "kf_lines",
    "deleted",
    "fused",
    "recent",
]


def parse_event_line(raw: str) -> dict[str, str] | None:
    text = raw.strip()
    for prefix, event_type in PREFIX_TO_EVENT.items():
        if not text.startswith(prefix):
            continue
        payload = text[len(prefix):].strip()
        event: dict[str, str] = {"event_type": event_type}
        for token in payload.split():
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            event[key] = value

        if event_type == "track":
            event.setdefault("stage", "unknown")
        elif event_type == "mapline_kf":
            event.setdefault("stage", "seed")
        elif event_type == "line_lm":
            event.setdefault("stage", "process_new_kf")
        elif event_type == "local_map_lines":
            event.setdefault("stage", "local_map_lines")

        return event
    return None


def as_int(value: str | None) -> int | None:
    if value is None or value in {"", "NA"}:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return int(float(value))
        except ValueError:
            return None


def field_present(events: list[dict[str, str]], key: str) -> bool:
    return any(key in event for event in events)


def sum_field(events: list[dict[str, str]], key: str) -> str:
    if not field_present(events, key):
        return "NA"
    total = 0
    for event in events:
        value = as_int(event.get(key))
        if value is not None:
            total += value
    return str(total)


def max_field(events: list[dict[str, str]], key: str) -> str:
    values = [value for event in events if (value := as_int(event.get(key))) is not None]
    if not values:
        return "NA"
    return str(max(values))


def first_field(events: list[dict[str, str]], key: str) -> str:
    for event in events:
        value = event.get(key)
        if value is not None:
            return value
    return "NA"


def last_field(events: list[dict[str, str]], key: str) -> str:
    for event in reversed(events):
        value = event.get(key)
        if value is not None:
            return value
    return "NA"


def count_equals(events: list[dict[str, str]], key: str, expected: str) -> str:
    return str(sum(1 for event in events if event.get(key) == expected))


def count_state(events: list[dict[str, str]], state: str) -> str:
    return str(sum(1 for event in events if event.get("state") == state))


def select_events(
    events: list[dict[str, str]],
    event_type: str,
    stage: str | None = None,
) -> list[dict[str, str]]:
    selected = [event for event in events if event.get("event_type") == event_type]
    if stage is not None:
        selected = [event for event in selected if event.get("stage") == stage]
    return selected


def build_summary(events: list[dict[str, str]]) -> list[tuple[str, str]]:
    track_vo = select_events(events, "track", "vo_cleanup")
    track_kf = select_events(events, "track", "kf_gate")
    track_outlier = select_events(events, "track", "outlier_cleanup")
    mapline_seed = select_events(events, "mapline_kf", "seed")
    line_lm = select_events(events, "line_lm", "process_new_kf")
    local_map = select_events(events, "local_map_lines")

    recent_growth_events = []
    for event in line_lm:
        recent_after = as_int(event.get("recent_after")) or 0
        recent_before = as_int(event.get("recent_before")) or 0
        recent_growth_events.append({"growth": str(max(0, recent_after - recent_before))})

    return [
        ("event_total", str(len(events))),
        ("track_vo_cleanup_events", str(len(track_vo))),
        ("track_vo_cleanup_first_frame", first_field(track_vo, "frame")),
        ("track_vo_cleanup_last_frame", last_field(track_vo, "frame")),
        ("track_vo_cleanup_vo_cleared_sum", sum_field(track_vo, "vo_cleared")),
        ("track_vo_cleanup_temporal_deleted_sum", sum_field(track_vo, "temporal_deleted")),
        ("track_vo_cleanup_max_matched_before", max_field(track_vo, "matched_before")),
        ("track_vo_cleanup_max_unique_before", max_field(track_vo, "unique_before")),
        ("track_vo_cleanup_max_unique_after", max_field(track_vo, "unique_after")),
        ("track_vo_cleanup_max_outlier_before", max_field(track_vo, "outlier_before")),
        ("track_vo_cleanup_max_outlier_after", max_field(track_vo, "outlier_after")),
        ("track_kf_gate_events", str(len(track_kf))),
        ("track_kf_gate_first_frame", first_field(track_kf, "frame")),
        ("track_kf_gate_last_frame", last_field(track_kf, "frame")),
        ("track_kf_gate_need_new_kf_yes", count_equals(track_kf, "need_new_kf", "yes")),
        ("track_kf_gate_create_kf_yes", count_equals(track_kf, "create_kf", "yes")),
        ("track_kf_gate_state_ok", count_state(track_kf, "OK")),
        ("track_kf_gate_state_recently_lost", count_state(track_kf, "RECENTLY_LOST")),
        ("track_kf_gate_state_lost", count_state(track_kf, "LOST")),
        ("track_kf_gate_state_not_initialized", count_state(track_kf, "NOT_INITIALIZED")),
        ("track_kf_gate_max_matched", max_field(track_kf, "matched")),
        ("track_kf_gate_max_unique", max_field(track_kf, "unique")),
        ("track_kf_gate_max_observed", max_field(track_kf, "observed")),
        ("track_kf_gate_max_volatile", max_field(track_kf, "volatile")),
        ("track_kf_gate_max_local_map", max_field(track_kf, "local_map")),
        ("track_outlier_cleanup_events", str(len(track_outlier))),
        ("track_outlier_cleanup_first_frame", first_field(track_outlier, "frame")),
        ("track_outlier_cleanup_last_frame", last_field(track_outlier, "frame")),
        ("track_outlier_cleanup_outlier_cleared_sum", sum_field(track_outlier, "outlier_cleared")),
        ("track_outlier_cleanup_max_matched_before", max_field(track_outlier, "matched_before")),
        ("track_outlier_cleanup_max_unique_before", max_field(track_outlier, "unique_before")),
        ("track_outlier_cleanup_max_unique_after", max_field(track_outlier, "unique_after")),
        ("track_outlier_cleanup_max_outlier_before", max_field(track_outlier, "outlier_before")),
        ("track_outlier_cleanup_max_outlier_after", max_field(track_outlier, "outlier_after")),
        ("mapline_kf_seed_events", str(len(mapline_seed))),
        ("mapline_kf_seed_first_frame", first_field(mapline_seed, "frame")),
        ("mapline_kf_seed_last_frame", last_field(mapline_seed, "frame")),
        ("mapline_kf_seed_first_kf", first_field(mapline_seed, "kf")),
        ("mapline_kf_seed_last_kf", last_field(mapline_seed, "kf")),
        ("mapline_kf_seed_considered_sum", sum_field(mapline_seed, "considered")),
        ("mapline_kf_seed_new_from_empty_sum", sum_field(mapline_seed, "new_from_empty")),
        ("mapline_kf_seed_recreate_low_obs_sum", sum_field(mapline_seed, "recreate_low_obs")),
        ("mapline_kf_seed_unproject_fail_sum", sum_field(mapline_seed, "unproject_fail")),
        ("mapline_kf_seed_new_sum", sum_field(mapline_seed, "new")),
        ("mapline_kf_seed_reused_sum", sum_field(mapline_seed, "reused")),
        ("mapline_kf_seed_max_carried_unique", max_field(mapline_seed, "carried_unique")),
        ("mapline_kf_seed_max_frame_unique_after", max_field(mapline_seed, "frame_unique_after")),
        ("mapline_kf_seed_max_obs", max_field(mapline_seed, "obs")),
        ("mapline_kf_seed_max_total", max_field(mapline_seed, "total")),
        ("line_lm_process_new_kf_events", str(len(line_lm))),
        ("line_lm_process_new_kf_first_kf", first_field(line_lm, "kf")),
        ("line_lm_process_new_kf_last_kf", last_field(line_lm, "kf")),
        ("line_lm_process_new_kf_add_obs_sum", sum_field(line_lm, "add_obs")),
        ("line_lm_process_new_kf_seeded_recent_sum", sum_field(line_lm, "seeded_recent")),
        ("line_lm_process_new_kf_recent_before_max", max_field(line_lm, "recent_before")),
        ("line_lm_process_new_kf_recent_after_max", max_field(line_lm, "recent_after")),
        ("line_lm_process_new_kf_recent_growth_sum", sum_field(recent_growth_events, "growth")),
        ("line_lm_process_new_kf_max_unique_lines", max_field(line_lm, "unique_lines")),
        ("line_lm_process_new_kf_max_unique_after", max_field(line_lm, "unique_after")),
        ("local_map_lines_events", str(len(local_map))),
        ("local_map_lines_first_kf", first_field(local_map, "kf")),
        ("local_map_lines_last_kf", last_field(local_map, "kf")),
        ("local_map_lines_new_sum", sum_field(local_map, "new")),
        ("local_map_lines_deleted_sum", sum_field(local_map, "deleted")),
        ("local_map_lines_fused_sum", sum_field(local_map, "fused")),
        ("local_map_lines_recent_max", max_field(local_map, "recent")),
        ("local_map_lines_total_max", max_field(local_map, "total")),
        ("local_map_lines_final_recent", last_field(local_map, "recent")),
        ("local_map_lines_final_total", last_field(local_map, "total")),
        ("local_map_lines_max_kf_lines", max_field(local_map, "kf_lines")),
    ]


def build_markdown(summary: dict[str, str], events: list[dict[str, str]]) -> str:
    track_stage_counts = Counter(
        event.get("stage", "unknown")
        for event in events
        if event.get("event_type") == "track"
    )

    lines = [
        "# Line Lifecycle Summary",
        "",
        "## Coverage",
        "",
        "| group | events | first | last |",
        "| --- | ---: | ---: | ---: |",
        "| track vo_cleanup | {track_vo_cleanup_events} | {track_vo_cleanup_first_frame} | {track_vo_cleanup_last_frame} |".format(**summary),
        "| track kf_gate | {track_kf_gate_events} | {track_kf_gate_first_frame} | {track_kf_gate_last_frame} |".format(**summary),
        "| track outlier_cleanup | {track_outlier_cleanup_events} | {track_outlier_cleanup_first_frame} | {track_outlier_cleanup_last_frame} |".format(**summary),
        "| keyframe seed | {mapline_kf_seed_events} | {mapline_kf_seed_first_frame} | {mapline_kf_seed_last_frame} |".format(**summary),
        "| local mapping process_new_kf | {line_lm_process_new_kf_events} | {line_lm_process_new_kf_first_kf} | {line_lm_process_new_kf_last_kf} |".format(**summary),
        "| LocalMapLines | {local_map_lines_events} | {local_map_lines_first_kf} | {local_map_lines_last_kf} |".format(**summary),
        "",
        "## Track",
        "",
        "| metric | value |",
        "| --- | ---: |",
        "| vo_cleared_sum | {track_vo_cleanup_vo_cleared_sum} |".format(**summary),
        "| temporal_deleted_sum | {track_vo_cleanup_temporal_deleted_sum} |".format(**summary),
        "| outlier_cleared_sum | {track_outlier_cleanup_outlier_cleared_sum} |".format(**summary),
        "| need_new_kf_yes | {track_kf_gate_need_new_kf_yes} |".format(**summary),
        "| create_kf_yes | {track_kf_gate_create_kf_yes} |".format(**summary),
        "| state_ok | {track_kf_gate_state_ok} |".format(**summary),
        "| state_recently_lost | {track_kf_gate_state_recently_lost} |".format(**summary),
        "| state_lost | {track_kf_gate_state_lost} |".format(**summary),
        "| state_not_initialized | {track_kf_gate_state_not_initialized} |".format(**summary),
        "| max_local_map | {track_kf_gate_max_local_map} |".format(**summary),
        "",
        "Track stage counts: " + ", ".join(f"{stage}={count}" for stage, count in sorted(track_stage_counts.items())),
        "",
        "## KeyFrame Seed",
        "",
        "| metric | value |",
        "| --- | ---: |",
        "| considered_sum | {mapline_kf_seed_considered_sum} |".format(**summary),
        "| new_from_empty_sum | {mapline_kf_seed_new_from_empty_sum} |".format(**summary),
        "| recreate_low_obs_sum | {mapline_kf_seed_recreate_low_obs_sum} |".format(**summary),
        "| unproject_fail_sum | {mapline_kf_seed_unproject_fail_sum} |".format(**summary),
        "| new_sum | {mapline_kf_seed_new_sum} |".format(**summary),
        "| reused_sum | {mapline_kf_seed_reused_sum} |".format(**summary),
        "| max_obs | {mapline_kf_seed_max_obs} |".format(**summary),
        "| max_total | {mapline_kf_seed_max_total} |".format(**summary),
        "",
        "## Local Mapping",
        "",
        "| metric | value |",
        "| --- | ---: |",
        "| add_obs_sum | {line_lm_process_new_kf_add_obs_sum} |".format(**summary),
        "| seeded_recent_sum | {line_lm_process_new_kf_seeded_recent_sum} |".format(**summary),
        "| recent_before_max | {line_lm_process_new_kf_recent_before_max} |".format(**summary),
        "| recent_after_max | {line_lm_process_new_kf_recent_after_max} |".format(**summary),
        "| recent_growth_sum | {line_lm_process_new_kf_recent_growth_sum} |".format(**summary),
        "| LocalMapLines new_sum | {local_map_lines_new_sum} |".format(**summary),
        "| LocalMapLines deleted_sum | {local_map_lines_deleted_sum} |".format(**summary),
        "| LocalMapLines fused_sum | {local_map_lines_fused_sum} |".format(**summary),
        "| LocalMapLines recent_max | {local_map_lines_recent_max} |".format(**summary),
        "| LocalMapLines final_total | {local_map_lines_final_total} |".format(**summary),
        "",
    ]
    return "\n".join(lines) + "\n"


def write_events_tsv(events: list[dict[str, str]], output_path: Path) -> None:
    extra_columns = sorted(
        {
            key
            for event in events
            for key in event.keys()
            if key not in EVENT_COLUMN_ORDER
        }
    )
    fieldnames = EVENT_COLUMN_ORDER + extra_columns
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(events)


def write_summary_txt(summary_items: list[tuple[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(f"{key}={value}\n" for key, value in summary_items),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize line lifecycle diagnostics from a TUM RGB-D run.log")
    parser.add_argument("--run-log", required=True, help="Path to run.log")
    parser.add_argument("--output-events-tsv", required=True, help="Path to write parsed lifecycle events TSV")
    parser.add_argument("--output-summary-txt", required=True, help="Path to write lifecycle key=value summary")
    parser.add_argument("--output-summary-md", required=True, help="Path to write lifecycle markdown summary")
    args = parser.parse_args()

    run_log = Path(args.run_log)
    if not run_log.is_file():
        raise FileNotFoundError(f"Missing run log: {run_log}")

    events: list[dict[str, str]] = []
    with run_log.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            event = parse_event_line(raw)
            if event is not None:
                events.append(event)

    summary_items = build_summary(events)
    summary = dict(summary_items)

    write_events_tsv(events, Path(args.output_events_tsv))
    write_summary_txt(summary_items, Path(args.output_summary_txt))

    output_md = Path(args.output_summary_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(build_markdown(summary, events), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
