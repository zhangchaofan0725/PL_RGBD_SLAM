# PL_RGBD_SLAM

`PL_RGBD_SLAM` is the frozen RGB-D point-line SLAM baseline prepared before XFeat integration.

This codebase is derived from ORB-SLAM3 and incrementally extended with a PLVS-inspired RGB-D line pipeline. The current baseline is intended to be:

- usable as a reproducible `Line.on=false` vs `Line.on=true` RGB-D benchmark baseline
- stable enough to continue development without reopening the Step 13 point-line patch loop
- the direct starting point for the next phase: XFeat dependency isolation and integration

## Current baseline scope

The current `PL_RGBD_SLAM` baseline provides:

- ORB-SLAM3-compatible RGB-D operation when `Line.on=false`
- point-line RGB-D tracking / local mapping / local BA support when `Line.on=true`
- viewer line overlay and headless TUM RGB-D runner support
- persistent weak-texture / textureless benchmark tooling under `evaluation/`

The internal C++ namespace remains `ORB_SLAM3` on purpose. Only the user-visible project name is changed to `PL_RGBD_SLAM`; internal build targets and the C++ namespace stay `ORB_SLAM3` so the frozen baseline remains easy to diff against upstream and against future XFeat work.

## Project status

- Point-line baseline status: frozen
- Step 13 status: plateau reached under the previous single-diff patch workflow
- Current next development phase: XFeat preparation (`WITH_XFEAT` isolation, then `XFeatProvider` integration)

For the detailed local archive and research notes, see the `PLVS2/` documentation outside this repository workspace.

## Build

Prerequisites remain the same as the upstream ORB-SLAM3-based stack: OpenCV, Eigen3, Pangolin, DBoW2, g2o, Sophus, and optional RealSense support.

Quick build:

```bash
chmod +x build.sh
./build.sh
```

Or use CMake directly:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4 --target ORB_SLAM3 rgbd_tum rgbd_tum_headless
```

This produces:

- `lib/libORB_SLAM3.so`
- example executables in `Examples/*`

## Running RGB-D examples

Interactive viewer run:

```bash
./Examples/RGB-D/rgbd_tum Vocabulary/ORBvoc.txt Examples/RGB-D/TUM3.yaml PATH_TO_SEQUENCE ASSOCIATION_FILE
```

Headless run:

```bash
./Examples/RGB-D/rgbd_tum_headless Vocabulary/ORBvoc.txt Examples/RGB-D/TUM3.yaml PATH_TO_SEQUENCE ASSOCIATION_FILE OUTPUT_DIR
```

## Benchmark entry point

The canonical RGB-D benchmark runner is:

```bash
evaluation/run_tum_rgbd_suite.sh --artifact-root /abs/path/to/artifacts
```

See [evaluation/TUM_RGBD_TEST_SUITE.md](evaluation/TUM_RGBD_TEST_SUITE.md) for details.

## XFeat handoff rules

If you continue development from this baseline:

- keep `WITH_XFEAT=OFF` as the default compile path
- keep `XFeat.on=false` as the default runtime path once XFeat is introduced
- do not break the existing `Line.on=false` regression baseline
- compare future changes against four configurations whenever possible:
  - ORB
  - ORB + Line
  - XFeat
  - XFeat + Line

## Upstream attribution

This repository is based on ORB-SLAM3 and reuses its original license / upstream research lineage. For the original work, please cite the ORB-SLAM3 paper and preserve the upstream license notices in source files.
