#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'HELP'
Usage:
  evaluation/run_tum_rgbd_suite.sh --artifact-root PATH [options]

Options:
  --artifact-root PATH   Required. Output directory for archived logs, configs and trajectories.
  --dataset-root PATH    Optional. Defaults to ../../datasets/tum_rgbd/sequences relative to repo root.
  --build-dir PATH       Optional. Defaults to <repo>/build_step9.
  --tiers LIST           Optional comma-separated tiers: smoke,functional,regression,benchmark. Default: all four.
  --case CASE_ID         Optional. Run only one case from evaluation/tum_rgbd_cases.tsv.
  --case-file PATH       Optional. Defaults to evaluation/tum_rgbd_cases.tsv.
  --skip-build           Optional. Reuse existing build outputs and skip configure/build.
  --vocab PATH           Optional. Defaults to <repo>/Vocabulary/ORBvoc.txt.
  --help                 Show this message.

The script builds rgbd_tum_headless, materializes an exact settings/association copy
for each case, runs the headless executable, evaluates per-run trajectories against
local TUM ground truth, and stores suite_summary.tsv / suite_summary.md plus
pair_summary.tsv / pair_summary.md for orb-vs-line comparison.
HELP
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CASE_FILE="${SCRIPT_DIR}/tum_rgbd_cases.tsv"
METRIC_SCRIPT="${SCRIPT_DIR}/evaluate_tum_metrics.py"
PAIR_SUMMARY_SCRIPT="${SCRIPT_DIR}/summarize_tum_benchmark.py"
LIFECYCLE_SCRIPT="${SCRIPT_DIR}/summarize_line_lifecycle.py"

ARTIFACT_ROOT=""
DATASET_ROOT="${REPO_ROOT}/../../datasets/tum_rgbd/sequences"
BUILD_DIR="${REPO_ROOT}/build_step9"
TIERS="smoke,functional,regression,benchmark"
CASE_FILTER=""
SKIP_BUILD=0
VOCAB_PATH="${REPO_ROOT}/Vocabulary/ORBvoc.txt"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifact-root)
      ARTIFACT_ROOT="$2"
      shift 2
      ;;
    --dataset-root)
      DATASET_ROOT="$2"
      shift 2
      ;;
    --build-dir)
      BUILD_DIR="$2"
      shift 2
      ;;
    --tiers)
      TIERS="$2"
      shift 2
      ;;
    --case)
      CASE_FILTER="$2"
      shift 2
      ;;
    --case-file)
      CASE_FILE="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --vocab)
      VOCAB_PATH="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${ARTIFACT_ROOT}" ]]; then
  echo "--artifact-root is required" >&2
  usage >&2
  exit 2
fi

mkdir -p "${ARTIFACT_ROOT}"

if [[ ! -f "${CASE_FILE}" ]]; then
  echo "Missing case file: ${CASE_FILE}" >&2
  exit 3
fi

if [[ ! -f "${METRIC_SCRIPT}" ]]; then
  echo "Missing metric script: ${METRIC_SCRIPT}" >&2
  exit 3
fi

if [[ ! -f "${PAIR_SUMMARY_SCRIPT}" ]]; then
  echo "Missing pair summary script: ${PAIR_SUMMARY_SCRIPT}" >&2
  exit 3
fi

if [[ ! -f "${LIFECYCLE_SCRIPT}" ]]; then
  echo "Missing lifecycle summary script: ${LIFECYCLE_SCRIPT}" >&2
  exit 3
fi

if [[ ! -d "${DATASET_ROOT}" ]]; then
  echo "Missing dataset root: ${DATASET_ROOT}" >&2
  exit 3
fi

if [[ ! -f "${VOCAB_PATH}" ]]; then
  VOCAB_TARBALL="${REPO_ROOT}/Vocabulary/ORBvoc.txt.tar.gz"
  if [[ -f "${VOCAB_TARBALL}" ]]; then
    echo "[BENCH] Extracting vocabulary from ${VOCAB_TARBALL}"
    tar -xf "${VOCAB_TARBALL}" -C "${REPO_ROOT}/Vocabulary"
  fi
fi

if [[ ! -f "${VOCAB_PATH}" ]]; then
  echo "Missing vocabulary: ${VOCAB_PATH}" >&2
  exit 3
fi

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo "[BENCH] Configuring build: ${BUILD_DIR}"
  cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" > "${ARTIFACT_ROOT}/build_configure.log" 2>&1
  echo "[BENCH] Building PL_RGBD_SLAM"
  cmake --build "${BUILD_DIR}" -j4 --target ORB_SLAM3 > "${ARTIFACT_ROOT}/build_orb_slam3.log" 2>&1
  echo "[BENCH] Building rgbd_tum_headless"
  cmake --build "${BUILD_DIR}" -j4 --target rgbd_tum_headless > "${ARTIFACT_ROOT}/build_rgbd_tum_headless.log" 2>&1
else
  echo "[BENCH] Skipping configure/build and reusing existing outputs from ${BUILD_DIR}"
fi

RUNNER="${REPO_ROOT}/Examples/RGB-D/rgbd_tum_headless"
if [[ ! -x "${RUNNER}" ]]; then
  echo "Missing headless runner: ${RUNNER}" >&2
  exit 4
fi

SUMMARY_TSV="${ARTIFACT_ROOT}/suite_summary.tsv"
SUMMARY_MD="${ARTIFACT_ROOT}/suite_summary.md"
PAIR_TSV="${ARTIFACT_ROOT}/pair_summary.tsv"
PAIR_MD="${ARTIFACT_ROOT}/pair_summary.md"

printf 'case_id\tpair_id\ttier\tline_mode\tsequence\tframe_limit\texit_code\tcomplete_tracking\tkeyframes\ttrajectory_poses\tlocal_ba\tlocal_ba_events\tlocal_map_lines\trelocalizations\treloc_stats_events\ttrack_stats_frames\ttrack_line_frames\ttrack_line_inlier_frames\tmax_line_matches\tmax_line_inliers\tmax_reloc_line_matches\tmax_reloc_line_inliers\tmax_line_edges\tmax_line_rgbd_edges\tsum_line_edges\tsum_line_rgbd_edges\tfinal_state\tok_frames\trecently_lost_frames\tlost_frames\tmedian_track_s\tmean_track_s\twall_s\tgt_metric_status\tgt_pose_pairs\tate_rmse\tate_scaled_rmse\tate_scale\trpe_pairs\trpe_rmse\tsleep_mode\tpost_wait_ms\n' > "${SUMMARY_TSV}"

IFS=',' read -r -a REQUESTED_TIERS <<< "${TIERS}"

tier_selected() {
  local tier="$1"
  local requested
  for requested in "${REQUESTED_TIERS[@]}"; do
    if [[ "${requested}" == "${tier}" ]]; then
      return 0
    fi
  done
  return 1
}

derive_settings_copy() {
  local src="$1"
  local dst="$2"
  local mode="$3"
  local value="0"
  if [[ "${mode}" == "on" ]]; then
    value="1"
  fi

  if grep -q '^Line\.on:' "${src}"; then
    sed "s/^Line\\.on:.*/Line.on: ${value}/" "${src}" > "${dst}"
  else
    cp "${src}" "${dst}"
    printf '\nLine.on: %s\n' "${value}" >> "${dst}"
  fi
}

extract_summary_value() {
  local summary_line="$1"
  local key="$2"
  echo "${summary_line}" | tr ' ' '\n' | awk -F'=' -v wanted="${key}" '$1 == wanted {print $2}'
}

extract_kv_file_value() {
  local path="$1"
  local key="$2"
  awk -F= -v wanted="${key}" '$1 == wanted {print substr($0, length($1) + 2); exit}' "${path}"
}

run_case() {
  local case_id="$1"
  local tier="$2"
  local sequence_rel="$3"
  local association_rel="$4"
  local settings_rel="$5"
  local frame_limit="$6"
  local line_mode="$7"
  local sleep_mode="$8"
  local post_wait_ms="$9"
  local pair_id="${10}"

  local case_dir="${ARTIFACT_ROOT}/runs/${case_id}"
  local sequence_dir="${DATASET_ROOT}/${sequence_rel}"
  local association_src="${REPO_ROOT}/${association_rel}"
  local settings_src="${REPO_ROOT}/${settings_rel}"
  local association_copy="${case_dir}/association.txt"
  local association_full="${case_dir}/association_full.txt"
  local settings_copy="${case_dir}/settings.yaml"
  local camera_traj="${case_dir}/CameraTrajectory.txt"
  local keyframe_traj="${case_dir}/KeyFrameTrajectory.txt"
  local run_log="${case_dir}/run.log"
  local case_summary="${case_dir}/summary.txt"
  local metric_summary="${case_dir}/trajectory_metrics.txt"
  local metric_log="${case_dir}/trajectory_metrics.log"
  local lifecycle_events="${case_dir}/line_lifecycle_events.tsv"
  local lifecycle_summary="${case_dir}/line_lifecycle_summary.txt"
  local lifecycle_summary_md="${case_dir}/line_lifecycle_summary.md"

  mkdir -p "${case_dir}"

  if [[ ! -d "${sequence_dir}" ]]; then
    echo "Missing sequence directory for ${case_id}: ${sequence_dir}" >&2
    return 10
  fi
  if [[ ! -f "${settings_src}" ]]; then
    echo "Missing settings file for ${case_id}: ${settings_src}" >&2
    return 12
  fi

  if [[ "${association_rel}" == GENERATE:* ]]; then
    local spec="${association_rel#GENERATE:}"
    local rgb_list="${spec%%:*}"
    local depth_list="${spec##*:}"
    local rgb_src="${sequence_dir}/${rgb_list}"
    local depth_src="${sequence_dir}/${depth_list}"
    if [[ ! -f "${rgb_src}" || ! -f "${depth_src}" ]]; then
      echo "Missing rgb/depth list for ${case_id}: ${rgb_src} ${depth_src}" >&2
      return 11
    fi
    python3 - "${rgb_src}" "${depth_src}" "${association_full}" <<'PY_ASSOC'
import sys


def read_pairs(path):
    pairs = []
    with open(path, 'r', encoding='utf-8') as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw or raw.startswith('#'):
                continue
            parts = raw.split()
            if len(parts) < 2:
                continue
            pairs.append((float(parts[0]), parts[1]))
    return pairs


rgb_path, depth_path, out_path = sys.argv[1:4]
rgb = read_pairs(rgb_path)
depth = read_pairs(depth_path)
max_diff = 0.02
used_depth = set()
matches = []
for rgb_ts, rgb_rel in rgb:
    best_idx = None
    best_diff = None
    for idx, (depth_ts, depth_rel) in enumerate(depth):
        if idx in used_depth:
            continue
        diff = abs(rgb_ts - depth_ts)
        if diff > max_diff:
            continue
        if best_diff is None or diff < best_diff:
            best_idx = idx
            best_diff = diff
    if best_idx is None:
        continue
    used_depth.add(best_idx)
    depth_ts, depth_rel = depth[best_idx]
    matches.append((rgb_ts, rgb_rel, depth_ts, depth_rel))

with open(out_path, 'w', encoding='utf-8') as handle:
    for rgb_ts, rgb_rel, depth_ts, depth_rel in matches:
        handle.write(f"{rgb_ts:.6f} {rgb_rel} {depth_ts:.6f} {depth_rel}\n")
PY_ASSOC
    head -n "${frame_limit}" "${association_full}" > "${association_copy}"
  else
    if [[ ! -f "${association_src}" ]]; then
      echo "Missing association file for ${case_id}: ${association_src}" >&2
      return 11
    fi
    head -n "${frame_limit}" "${association_src}" > "${association_copy}"
  fi

  derive_settings_copy "${settings_src}" "${settings_copy}" "${line_mode}"

  local exit_code=0
  set +e
  (
    export LD_LIBRARY_PATH="${REPO_ROOT}/lib:${LD_LIBRARY_PATH:-}"
    "${RUNNER}" "${VOCAB_PATH}" "${settings_copy}" "${sequence_dir}" "${association_copy}" \
      "${camera_traj}" "${keyframe_traj}" "${sleep_mode}" "${post_wait_ms}"
  ) 2>&1 | tee "${run_log}"
  exit_code=${PIPESTATUS[0]}
  set -e

  local summary_line
  summary_line="$(grep '\[HEADLESS_SUMMARY\]' "${run_log}" | tail -n 1 || true)"
  local final_state="MISSING"
  local ok_frames="0"
  local recently_lost_frames="0"
  local lost_frames="0"
  local median_track_s="NA"
  local mean_track_s="NA"
  local wall_s="NA"
  if [[ -n "${summary_line}" ]]; then
    final_state="$(extract_summary_value "${summary_line}" "final_state")"
    ok_frames="$(extract_summary_value "${summary_line}" "ok_frames")"
    recently_lost_frames="$(extract_summary_value "${summary_line}" "recently_lost_frames")"
    lost_frames="$(extract_summary_value "${summary_line}" "lost_frames")"
    median_track_s="$(extract_summary_value "${summary_line}" "median_track_s")"
    mean_track_s="$(extract_summary_value "${summary_line}" "mean_track_s")"
    wall_s="$(extract_summary_value "${summary_line}" "wall_s")"
  fi

  local keyframes="0"
  if [[ -f "${keyframe_traj}" ]]; then
    keyframes="$(wc -l < "${keyframe_traj}")"
    keyframes="${keyframes//[[:space:]]/}"
  fi

  local trajectory_poses="0"
  if [[ -f "${camera_traj}" ]]; then
    trajectory_poses="$(wc -l < "${camera_traj}")"
    trajectory_poses="${trajectory_poses//[[:space:]]/}"
  fi

  local local_ba="no"
  local local_ba_events="0"
  local max_line_edges="0"
  local max_line_rgbd_edges="0"
  local sum_line_edges="0"
  local sum_line_rgbd_edges="0"
  local ba_metrics
  ba_metrics="$(python3 - "${run_log}" <<'PY'
import re
import sys

count = 0
max_line = 0
max_rgbd = 0
sum_line = 0
sum_rgbd = 0
line_re = re.compile(r'line_edges=(\d+)')
rgbd_re = re.compile(r'line_rgbd_edges=(\d+)')
with open(sys.argv[1], 'r', encoding='utf-8') as handle:
    for raw in handle:
        if '[LocalBAStats]' not in raw:
            continue
        count += 1
        line_match = line_re.search(raw)
        rgbd_match = rgbd_re.search(raw)
        if line_match:
            value = int(line_match.group(1))
            sum_line += value
            max_line = max(max_line, value)
        if rgbd_match:
            value = int(rgbd_match.group(1))
            sum_rgbd += value
            max_rgbd = max(max_rgbd, value)
print(count, max_line, max_rgbd, sum_line, sum_rgbd)
PY
)"
  read -r local_ba_events max_line_edges max_line_rgbd_edges sum_line_edges sum_line_rgbd_edges <<< "${ba_metrics}"
  if [[ "${local_ba_events}" != "0" ]]; then
    local_ba="yes"
  fi

  local local_map_lines="no"
  if grep -q '\[LocalMapLines\]' "${run_log}"; then
    local_map_lines="yes"
  fi

  local relocalizations="0"
  relocalizations="$(grep -c 'Relocalized!!' "${run_log}" || true)"

  local reloc_stats_events="0"
  local max_reloc_line_matches="0"
  local max_reloc_line_inliers="0"
  local reloc_metrics
  reloc_metrics="$(python3 - "${run_log}" <<'PY'
import re
import sys

count = 0
max_matches = 0
max_inliers = 0
matches_re = re.compile(r'line_matches=(\d+)')
inliers_re = re.compile(r'line_inliers=(\d+)')
with open(sys.argv[1], 'r', encoding='utf-8') as handle:
    for raw in handle:
        if '[RelocStats]' not in raw:
            continue
        count += 1
        match = matches_re.search(raw)
        inlier = inliers_re.search(raw)
        if match:
            max_matches = max(max_matches, int(match.group(1)))
        if inlier:
            max_inliers = max(max_inliers, int(inlier.group(1)))
print(count, max_matches, max_inliers)
PY
)"
  read -r reloc_stats_events max_reloc_line_matches max_reloc_line_inliers <<< "${reloc_metrics}"

  local track_stats_frames="0"
  local track_line_frames="0"
  local track_line_inlier_frames="0"
  local max_line_matches="0"
  local max_line_inliers="0"
  local track_metrics
  track_metrics="$(python3 - "${run_log}" <<'PY'
import re
import sys

count = 0
line_frames = 0
line_inlier_frames = 0
max_matches = 0
max_inliers = 0
matches_re = re.compile(r'line_matches=(\d+)')
inliers_re = re.compile(r'line_inliers=(\d+)')
with open(sys.argv[1], 'r', encoding='utf-8') as handle:
    for raw in handle:
        if '[TrackStats]' not in raw:
            continue
        count += 1
        match = matches_re.search(raw)
        inlier = inliers_re.search(raw)
        if match:
            value = int(match.group(1))
            if value > 0:
                line_frames += 1
            max_matches = max(max_matches, value)
        if inlier:
            value = int(inlier.group(1))
            if value > 0:
                line_inlier_frames += 1
            max_inliers = max(max_inliers, value)
print(count, line_frames, line_inlier_frames, max_matches, max_inliers)
PY
)"
  read -r track_stats_frames track_line_frames track_line_inlier_frames max_line_matches max_line_inliers <<< "${track_metrics}"

  local complete_tracking="no"
  if [[ "${exit_code}" -eq 0 && "${final_state}" != "LOST" && "${lost_frames}" == "0" && "${keyframes}" != "0" ]]; then
    complete_tracking="yes"
  fi

  local gt_metric_status="NA"
  local gt_pose_pairs="0"
  local ate_rmse="NA"
  local ate_scaled_rmse="NA"
  local ate_scale="NA"
  local rpe_pairs="0"
  local rpe_rmse="NA"
  local gt_file="${sequence_dir}/groundtruth.txt"
  if [[ -f "${gt_file}" && -s "${camera_traj}" ]]; then
    local metric_exit=0
    set +e
    python3 "${METRIC_SCRIPT}" \
      --groundtruth "${gt_file}" \
      --estimated "${camera_traj}" \
      --save-aligned "${case_dir}/CameraTrajectory_aligned.txt" \
      --save-associations "${case_dir}/trajectory_associations.txt" \
      > "${metric_summary}" 2> "${metric_log}"
    metric_exit=$?
    set -e

    if [[ "${metric_exit}" -eq 0 ]]; then
      gt_metric_status="$(extract_kv_file_value "${metric_summary}" "status")"
      gt_pose_pairs="$(extract_kv_file_value "${metric_summary}" "pose_pairs")"
      ate_rmse="$(extract_kv_file_value "${metric_summary}" "ate_rmse")"
      ate_scaled_rmse="$(extract_kv_file_value "${metric_summary}" "ate_scaled_rmse")"
      ate_scale="$(extract_kv_file_value "${metric_summary}" "ate_scale")"
      rpe_pairs="$(extract_kv_file_value "${metric_summary}" "rpe_pairs")"
      rpe_rmse="$(extract_kv_file_value "${metric_summary}" "rpe_rmse")"
    else
      gt_metric_status="eval_error"
    fi
  fi

  {
    echo "case_id=${case_id}"
    echo "pair_id=${pair_id}"
    echo "tier=${tier}"
    echo "line_mode=${line_mode}"
    echo "sequence=${sequence_rel}"
    echo "frame_limit=${frame_limit}"
    echo "exit_code=${exit_code}"
    echo "complete_tracking=${complete_tracking}"
    echo "keyframes=${keyframes}"
    echo "trajectory_poses=${trajectory_poses}"
    echo "local_ba=${local_ba}"
    echo "local_ba_events=${local_ba_events}"
    echo "local_map_lines=${local_map_lines}"
    echo "relocalizations=${relocalizations}"
    echo "reloc_stats_events=${reloc_stats_events}"
    echo "track_stats_frames=${track_stats_frames}"
    echo "track_line_frames=${track_line_frames}"
    echo "track_line_inlier_frames=${track_line_inlier_frames}"
    echo "max_line_matches=${max_line_matches}"
    echo "max_line_inliers=${max_line_inliers}"
    echo "max_reloc_line_matches=${max_reloc_line_matches}"
    echo "max_reloc_line_inliers=${max_reloc_line_inliers}"
    echo "max_line_edges=${max_line_edges}"
    echo "max_line_rgbd_edges=${max_line_rgbd_edges}"
    echo "sum_line_edges=${sum_line_edges}"
    echo "sum_line_rgbd_edges=${sum_line_rgbd_edges}"
    echo "final_state=${final_state}"
    echo "ok_frames=${ok_frames}"
    echo "recently_lost_frames=${recently_lost_frames}"
    echo "lost_frames=${lost_frames}"
    echo "median_track_s=${median_track_s}"
    echo "mean_track_s=${mean_track_s}"
    echo "wall_s=${wall_s}"
    echo "gt_metric_status=${gt_metric_status}"
    echo "gt_pose_pairs=${gt_pose_pairs}"
    echo "ate_rmse=${ate_rmse}"
    echo "ate_scaled_rmse=${ate_scaled_rmse}"
    echo "ate_scale=${ate_scale}"
    echo "rpe_pairs=${rpe_pairs}"
    echo "rpe_rmse=${rpe_rmse}"
    echo "sleep_mode=${sleep_mode}"
    echo "post_wait_ms=${post_wait_ms}"
  } > "${case_summary}"

  python3 "${LIFECYCLE_SCRIPT}" \
    --run-log "${run_log}" \
    --output-events-tsv "${lifecycle_events}" \
    --output-summary-txt "${lifecycle_summary}" \
    --output-summary-md "${lifecycle_summary_md}"

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${case_id}" "${pair_id}" "${tier}" "${line_mode}" "${sequence_rel}" "${frame_limit}" "${exit_code}" \
    "${complete_tracking}" "${keyframes}" "${trajectory_poses}" "${local_ba}" "${local_ba_events}" \
    "${local_map_lines}" "${relocalizations}" "${reloc_stats_events}" "${track_stats_frames}" \
    "${track_line_frames}" "${track_line_inlier_frames}" "${max_line_matches}" "${max_line_inliers}" \
    "${max_reloc_line_matches}" "${max_reloc_line_inliers}" "${max_line_edges}" "${max_line_rgbd_edges}" \
    "${sum_line_edges}" "${sum_line_rgbd_edges}" "${final_state}" "${ok_frames}" "${recently_lost_frames}" \
    "${lost_frames}" "${median_track_s}" "${mean_track_s}" "${wall_s}" "${gt_metric_status}" \
    "${gt_pose_pairs}" "${ate_rmse}" "${ate_scaled_rmse}" "${ate_scale}" "${rpe_pairs}" "${rpe_rmse}" \
    "${sleep_mode}" "${post_wait_ms}" >> "${SUMMARY_TSV}"

  return "${exit_code}"
}

selected_count=0
while IFS='|' read -r case_id tier sequence_rel association_rel settings_rel frame_limit line_mode sleep_mode post_wait_ms pair_id; do
  [[ -z "${case_id}" || "${case_id}" =~ ^# ]] && continue
  if [[ -n "${CASE_FILTER}" && "${case_id}" != "${CASE_FILTER}" ]]; then
    continue
  fi
  if ! tier_selected "${tier}"; then
    continue
  fi

  selected_count=$((selected_count + 1))
  echo "[BENCH] Running ${case_id}"
  run_case "${case_id}" "${tier}" "${sequence_rel}" "${association_rel}" "${settings_rel}" \
    "${frame_limit}" "${line_mode}" "${sleep_mode}" "${post_wait_ms}" "${pair_id}"
done < "${CASE_FILE}"

if [[ "${selected_count}" -eq 0 ]]; then
  echo "No cases selected." >&2
  exit 5
fi

{
  echo "# TUM RGB-D Suite Summary"
  echo
  echo "| case_id | tier | line_mode | sequence | frames | complete | final_state | ok_frames | traj_poses | relocs | line_rgbd_max | ATE | RPE |"
  echo "| --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
  tail -n +2 "${SUMMARY_TSV}" | while IFS=$'\t' read -r case_id pair_id tier line_mode sequence frame_limit exit_code complete_tracking keyframes trajectory_poses local_ba local_ba_events local_map_lines relocalizations reloc_stats_events track_stats_frames track_line_frames track_line_inlier_frames max_line_matches max_line_inliers max_reloc_line_matches max_reloc_line_inliers max_line_edges max_line_rgbd_edges sum_line_edges sum_line_rgbd_edges final_state ok_frames recently_lost_frames lost_frames median_track_s mean_track_s wall_s gt_metric_status gt_pose_pairs ate_rmse ate_scaled_rmse ate_scale rpe_pairs rpe_rmse sleep_mode post_wait_ms; do
    echo "| ${case_id} | ${tier} | ${line_mode} | ${sequence} | ${frame_limit} | ${complete_tracking} | ${final_state} | ${ok_frames} | ${trajectory_poses} | ${relocalizations} | ${max_line_rgbd_edges} | ${ate_rmse} | ${rpe_rmse} |"
  done
} > "${SUMMARY_MD}"

python3 "${PAIR_SUMMARY_SCRIPT}" \
  --summary "${SUMMARY_TSV}" \
  --output-tsv "${PAIR_TSV}" \
  --output-md "${PAIR_MD}"

echo "[BENCH] Summary written to ${SUMMARY_TSV}"
echo "[BENCH] Markdown summary written to ${SUMMARY_MD}"
echo "[BENCH] Pair summary written to ${PAIR_TSV}"
echo "[BENCH] Pair markdown written to ${PAIR_MD}"
echo "[BENCH] Per-case lifecycle summaries written under ${ARTIFACT_ROOT}/runs/*/line_lifecycle_summary.txt"
