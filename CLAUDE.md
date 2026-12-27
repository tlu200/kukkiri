# CLAUDE.md

Personal fork of [treehog2/kukkiri](https://github.com/treehog2/kukkiri). Remotes: `origin` is the fork
(tlu200/kukkiri), `upstream` is treehog2/kukkiri. Development happens mainly on macOS on Apple Silicon (MPS).
Upstream targets NVIDIA first, then AMD and Windows. The Mac is the "experimental" platform.

**Goal and priorities.** The main aim is to restore videos with **kiyo-ltx-v1.2 on the Mac**. This machine has
48 GB, which passes the 36 GB gate. The fork is for personal use only, so:

- Choose what is convenient over what upstream would accept.
- Mac-only changes and hacks are fine, and so are changed defaults and CLI options.
- There is no rebranding requirement.
- The only constraint on the NVIDIA, AMD and Windows paths is to keep `git merge upstream/main` manageable.

**Branches.**

- `main` mirrors upstream.
- Fork work goes on `mac`.
- To sync, merge `upstream/main` into `main`, then merge `main` into `mac`.

**Task board.** [TASKS.md](TASKS.md) is local and untracked (excluded with `.git/info/exclude`).

- Read it at the start of a session.
- Update it when a task starts, finishes or is found: change its status, add new tasks, and move done ones to "Done"
  with the date.

kukkiri restores mosaic-censored video, and `add-mosaic` does the reverse. It is a streaming pipeline: decode, then
detect (RF-DETR segmentation), track, restore, blend, then encode and mux with audio and subtitles. Restoration uses
BasicVSR++ ("kiyo") or an LTX-2.5 22B LoRA ("kiyo-ltx"). Licence is GPL-3.0-only (see CONTRIBUTING.md: a
distributed fork must use another name and logo).

## Dev environment (macOS)

- `.venv/` was created with Python 3.13 from uv (the system `python3` on this machine is 3.8, which is too old).
  Use `.venv/bin/python`, or run `source .venv/bin/activate`.
- Install: `uv pip install --python .venv/bin/python -e ".[gui]" pytest pip "torch==2.14.0" "torchvision==0.29.0"`
  - Editable install. torch is pinned to the version upstream ships (packaging/linux/requirements-torch.txt).
  - pip is needed by `tests/test_update.py`.
- kiyo-ltx extras **are installed**. To reinstall them:
  `uv pip install --python .venv/bin/python -e ".[gui,ltx]" "torch==2.14.0" "torchvision==0.29.0"`, then
  `uv pip install --python .venv/bin/python --no-deps torchaudio==2.11.0 cloudpickle "ltx-core @ $LTX#subdirectory=packages/ltx-core" "ltx-pipelines @ $LTX#subdirectory=packages/ltx-pipelines"`.
  `$LTX` is the LTX-2 archive URL in README "Mac".
  - The pinned `av==18.1.0` has been yanked upstream on PyPI (double free when decoding audio with custom channel
    layouts; 18.1.1 fixes it).
  - The kiyo-ltx weights (about 16–17 GB) are not downloaded yet. The first `restore --model kiyo-ltx-v1.2`
    downloads them, or run `kukkiri download-weights --model kiyo-ltx-v1.2`.
- ffmpeg comes from Homebrew (`/opt/homebrew/bin/ffmpeg`, 8.x).
- Weights download on first use to `~/.cache/kukkiri/weights/<version>`, or `KUKKIRI_WEIGHTS`. Logs go to
  `~/.cache/kukkiri/logs` (the last 30 are kept).
- Run: `.venv/bin/kukkiri restore in.mp4 -o out.mp4`, `kukkiri check`, `kukkiri-gui` (PySide6), or
  `python -m kukkiri ...`.
- There is no linter or formatter config and no CI. Match the surrounding style: long lines (about 120 or more), type
  hints, `from __future__ import annotations`, few comments.

## Tests

`.venv/bin/python -m pytest -q`. The full suite takes about 2.5 minutes. The tests are unit tests that need no GPU
and no weights. They monkeypatch device and RAM detection; some need ffmpeg, PySide6 or the ltx extras, and those
skip if it is missing.

- Two tests in `test_weights_download.py` bind a localhost HTTP server. Inside Claude Code on this machine the bind
  is refused (`PermissionError: [Errno 1]`), even with the Bash sandbox off. Ignore those two, or run them in a normal
  terminal.
- **Baseline on this Mac:** some tests fail on a clean `main` because upstream's suite assumes a non-Mac machine.
  Before deciding a failure is a regression, compare against the list in
  [tests/KNOWN_FAILURES_MACOS.md](tests/KNOWN_FAILURES_MACOS.md), or re-run the test on a clean `main`.
- Run one file with `pytest tests/test_x.py -q`.
- Golden data is in `tests/data/` (patch golden file, blend masks, golden.mp4).
- The autouse fixture in tests/conftest.py pins the shipped detector.

## Architecture map

The CLI and GUI both drive `remaster.remaster()`. The GUI runs `python -m kukkiri restore ...` as a QProcess and
parses its output.

| Module | Role |
|---|---|
| `cli.py` | argparse subcommands: `restore`, `add-mosaic`, `apply`, `check`, `download-weights`, `estimate`, plus the internal `_parts` and `_custom`. Data flow: `_restore`, then `_restore_one`, then `_run_remaster`. Holds the Mac kiyo-ltx gate (`MAC_LTX_MIN_GB = 36`) |
| `remaster.py` | Orchestrator. `remaster()` retries after OOM and repairs truncated sources. `_build_models` builds the detector, the kiyo restorer and the optional LTX restorer. `_produce_jobs` and `_detect_loop` run detection and tracking. LTX can run staged or streamed |
| `streaming.py` | `restore_stream`: the streaming engine, with job sources, span emission, GPU blending, LTX-or-kiyo routing (`routes_to_ltx`) and a stall watchdog |
| `detector.py` | `CensorDetector` (RF-DETR). TensorRT path on NVIDIA only. On MPS the batch is capped at `MPS_BATCH = 8` |
| `tracker.py` | `GappedTracker` / `Track`: merges and follows regions and bridges short gaps |
| `restorer.py`, `basicvsrpp_net.py` | kiyo (BasicVSR++). fp16 on cuda/mps. TensorRT and CUDA graphs on NVIDIA only |
| `ltx.py`, `staged.py`, `vae_conv.py` | kiyo-ltx: `LtxRestorer`, which handles quantised linears, block streaming and residency, LoRA merging and VAE tiling. `staged.py` runs LTX as separate passes spooled to disk |
| `geometry.py` | crop canvases, clip spans and seams (96-frame clips crossfaded), blend masks |
| `video_io.py` | ffprobe/ffmpeg helpers and encoder arguments (`h264_videotoolbox` / `hevc_videotoolbox` on darwin) |
| `video_io_gpu.py` / `video_io_sw.py` | NVDEC/NVENC via PyNvVideoCodec, or CPU ffmpeg pipes (`FfmpegFrameStore`, `FfmpegVideoWriter`). **The Mac always uses `_sw`** |
| `mux.py` | `LiveMuxer`: audio and subtitle mux, a growing MP4 for live watching, and the output `comment` metadata |
| `patch.py`, `apply_app.py` | `--patch` files, and `kukkiri apply` to rebuild a restored video from the original plus the patch |
| `add_mosaic.py`, `vr.py`, `full_frame.py`, `split.py` | add-mosaic. VR180 sbs (NVIDIA only). Full-frame LTX. Multi-GPU split (NVIDIA only) |
| `weights.py`, `custom.py` | Model registry: the `RELEASES` dict (version → files, sizes, sha256), `MODELS`, detectors, HF download. `custom.py` handles user models (detector and/or LoRA folder) |
| `device.py`, `limits.py`, `health.py`, `estimate.py` | Device choice (`KUKKIRI_DEVICE` = cuda/mps/cpu), memory and GPU-time limits, the log file and `check` diagnostics, time estimates |
| `gui.py`, `i18n.py`, `theme.py`, `watch.py`, `preview.py` | PySide6 desktop app, translations, VLC "Watch", before/after previews |
| `update.py` | update and announcement check (see "Upstream coupling" below) |

### Mac (MPS) specifics

- `device.pick()` returns MPS when CUDA is absent. `device.nvidia()` and `device.nv_video()` are False, so there is no
  TensorRT, no NVDEC/NVENC, no CUDA graphs and no multi-GPU split.
- `device.gpu_lock()` is a no-op on CUDA. On MPS and CPU it is a global RLock that serialises GPU work.
- Frame cache: `FfmpegFrameStore`, sized by `KUKKIRI_FRAME_BUDGET_GB` (default 2).
- kiyo-ltx:
  - CLI only. The GUI drops LTX models and LTX sliders when `gui.MAC` is True.
  - Refused below 36 GB RAM. No `--full-frame` and no `--vr`. Staged mode and resident blocks are off on MPS.
  - About 1 fps.
- The GUI on a Mac also hides the "Shut down" when-done action, VR, GPU memory and GPU time.
- Known Mac kiyo-ltx gaps found so far (not fixed yet):
  - Pinned-host-memory code in `ltx.py` (`_HostPark.release`) calls `torch._C._host_emptyCache`, which is a
    CUDA-only binding. It does not exist in macOS torch builds. `buffered` asserts that CUDA is present.
  - `kukkiri check --model kiyo-ltx-*` reports "needs an NVIDIA or AMD GPU" on a Mac (`cli._check`). It was not
    updated for the 0.19.7/0.19.8 Mac gate in `_restore`. `restore` itself is allowed.
- Problems seen on another machine will be brought into a later session. Start from that run's log in
  `~/.cache/kukkiri/logs`.

## Conventions

- User-facing GUI strings go through `i18n.tr("English text", **kw)`. Add a row to `i18n._STRINGS`:
  `"English": (ko, zh_CN, zh_TW)`, with matching `{placeholders}`. `tests/test_custom.py` enforces this for
  `custom.Unfit` messages.
- Tuning knobs are `KUKKIRI_*` environment variables, read where they are used: `grep -rn 'KUKKIRI_' kukkiri/`.
- Version: the source stays at `0.0.0.dev0`. `packaging/stamp_version.py <ver>` stamps pyproject.toml and
  `__init__.py` for releases.
- CHANGELOG.md has upstream's user-facing release notes.

## Upstream coupling (relevant for a fork)

- These point at upstream:
  - `constants.PUBLIC_REPO` (GitHub releases) and `constants.HF_REPO` / `weights.BASE` (HF weights at
    treehog/kukkiri).
  - The Discord invite, the issue links in gui.py, the Dockerfile and packaging/windows (ghcr.io/treehog2).
  - Some tests assert treehog URLs.
- The GUI checks HF `announcements.json` and GitHub `releases/latest` about 2 s after start. Override these with
  `KUKKIRI_UPDATE_URL` / `KUKKIRI_ANNOUNCE_URL`. Set `HF_ENDPOINT` for a weights mirror.
- Sync upstream with `git fetch upstream && git merge upstream/main`. Upstream commits are whole releases
  ("0.19.8: ..."), so expect large merges. Keep fork changes in separate modules or small, well-delimited edits
  where you can.
- Because the fork is personal, the upstream URLs and the update check can stay. Change them only if they get in the
  way.
