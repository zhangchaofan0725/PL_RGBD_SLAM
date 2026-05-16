# PL_RGBD_SLAM TUM RGB-D Test Suite

This repository provides a viewer-free RGB-D regression and benchmark entry point for the `PL_RGBD_SLAM` point-line baseline:

- executable: `Examples/RGB-D/rgbd_tum_headless`
- suite script: `evaluation/run_tum_rgbd_suite.sh`
- fixed case matrix: `evaluation/tum_rgbd_cases.tsv`
- per-run metric evaluator: `evaluation/evaluate_tum_metrics.py`
- orb-vs-line pair summarizer: `evaluation/summarize_tum_benchmark.py`

## Why this exists

`Examples/RGB-D/rgbd_tum` is still useful for interactive runs, but in the current environment it can crash during Pangolin / GDK / X11 window teardown after trajectories have already been exported. The headless runner keeps the SLAM path unchanged while removing the viewer from the validation path.

From Step 13 onward, the suite became the persistent acceptance path for the weak-texture / textureless discussion. From the current frozen baseline onward, it is also the handoff benchmark for future XFeat integration.

## What the headless runner does

`rgbd_tum_headless`:

- uses `ORB_SLAM3::System(..., false)` to skip viewer creation
- reuses the standard RGB-D tracking path
- optionally sleeps by timestamp (`sleep_mode=timestamp`) for longer runs
- optionally waits before shutdown so `LocalMapping` and local BA can consume queued work
- exports `CameraTrajectory.txt` and `KeyFrameTrajectory.txt` to explicit output paths
- prints a final `[HEADLESS_SUMMARY]` line with processed frame count, tracking-state counters and timing

## Benchmark tiers

The suite is fixed in `evaluation/tum_rgbd_cases.tsv` and currently separates:

- `smoke`: short textured near runs for `Line.on=false` and `Line.on=true`
- `functional`: 300-frame textured near control pair
- `regression`: 180-frame textured far control pair
- `benchmark`: one full textured far control pair plus two weak-texture pairs (`structure_notexture_near`, `structure_notexture_far`)

Each case materializes:

- an exact settings copy
- an exact association copy
- terminal log
- `line_lifecycle_events.tsv`
- `line_lifecycle_summary.txt`
- `line_lifecycle_summary.md`
- `CameraTrajectory.txt`
- `KeyFrameTrajectory.txt`
- `CameraTrajectory_aligned.txt`
- `trajectory_associations.txt`
- per-case `summary.txt`

The suite root stores:

- `suite_summary.tsv`
- `suite_summary.md`
- `pair_summary.tsv`
- `pair_summary.md`

## Saved metrics

The suite persists the benchmark fields that define whether the point-line baseline helps in texture-poor RGB-D scenes:

- tracking completeness: `complete_tracking`, `final_state`, `ok_frames`, `lost_frames`, `trajectory_poses`
- recovery behavior: `relocalizations`, `recently_lost_frames`, `RelocStats` line maxima
- optimization consumption: `local_ba_events`, `max_line_edges`, `max_line_rgbd_edges`, `sum_line_edges`, `sum_line_rgbd_edges`
- line usage during tracking: `track_line_frames`, `track_line_inlier_frames`, `max_line_matches`, `max_line_inliers`
- trajectory quality when available: rigid-alignment `ATE`, translational `RPE`, matched pose count

`pair_summary.tsv` is the canonical orb-vs-line comparison table. It prioritizes completeness / state / coverage before ATE, so weak-texture robustness is not reduced to one error number.

## Usage

Run the full suite:

```bash
evaluation/run_tum_rgbd_suite.sh       --artifact-root /abs/path/to/PLVS2/ARTIFACTS/STEP_13_benchmark
```

Run only the weak-texture benchmark cases:

```bash
evaluation/run_tum_rgbd_suite.sh       --artifact-root /abs/path/to/PLVS2/ARTIFACTS/STEP_13_lowtex       --tiers benchmark
```

Run only one fixed case:

```bash
evaluation/run_tum_rgbd_suite.sh       --artifact-root /abs/path/to/PLVS2/ARTIFACTS/STEP_13_case       --case benchmark_line_fr3_nstr_tex_near_240
```

## Notes

- `PL_RGBD_SLAM` is the user-visible project name; the internal C++ namespace remains `ORB_SLAM3` to keep the frozen baseline diff small and stable.
- The suite intentionally does not change `WITH_XFEAT`; this remains a no-libtorch path.
- `Examples/RGB-D/TUM3.yaml` stays the line-off baseline. The suite derives per-run line-on copies instead of changing the repository default.
- If the acceptance target changes again, update both the case table and the persisted metric fields instead of inventing a one-off command.
