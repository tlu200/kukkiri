# Known test failures on macOS (Apple Silicon)

This baseline comes from a clean `main` at 0.19.8 (upstream commit 8de1e03), run on 2026-12-27.

- Machine and stack: M5 Max with 48 GB, macOS 27.2, Python 3.13, torch 2.14.0 (MPS), opencv 5.0, Homebrew ffmpeg
  8.1.2, PySide6 6.12. The kiyo-ltx extras are installed (`.[gui,ltx]` + ltx-core/ltx-pipelines).
- Result: **35 failed, 791 passed, 11 skipped** (`.venv/bin/python -m pytest -q`). Without the ltx extras it is
  33 failed, 783 passed, 15 skipped. On `mac` (2026-12-28, ltx extras installed): **29 failed, 827 passed,
  11 skipped** (the list below minus the six fixed `ltx.py` tests; the flaky `test_mux` case passed in that run).
  After the GUI started listing kiyo-ltx on a Mac (2026-12-28): **22 failed, 835 passed, 10 skipped** (the seven
  `gui.MAC` tests below marked as passing on `mac` now pass too).

Upstream develops and tests on NVIDIA Linux and Windows. Most tests below assume a non-Mac machine and do not
monkeypatch the device. A failure that is **not** listed here is probably a regression.

## Claude Code environment (the code is fine)

These tests bind a localhost HTTP server. In this machine's Claude Code (Apple Claude Code) the bind is refused
(`PermissionError: [Errno 1]`), even with the Bash sandbox off. They should pass in a normal terminal.

- test_weights_download.py: `test_a_dropped_download_continues_where_it_stopped`,
  `test_a_missing_file_fails_at_once_instead_of_retrying`

## Tests that assume a non-Mac platform

Each group below fails because Mac-specific code takes a different branch.

**`device.pick()` returns MPS, and `remaster._ltx_staged()` is always False on MPS:**

- test_staged_defaults.py: `test_staged_mode_defaults_kiyo_to_batch_1`, `test_forced_staged_mode_gets_the_defaults_too`
- test_low_ram.py: `test_staged_when_ram_is_short[22.5-15.9-True]`, `[11-64-True]`
- test_ltx_one_pass.py: four `test_one_pass_where_it_fits[...-True]` cases, and
  `test_one_pass_on_a_12_gb_card_holds_1_gb_of_frames`

**`gui.MAC` hides the kiyo-ltx models and LTX settings and drops "Shut down":**

On `mac` the GUI lists kiyo-ltx and its settings on a Mac with at least 36 GB of memory, so on this machine the
test_custom.py, test_weights_folder.py and test_settings_area.py tests below pass there. The test_when_done.py ones
still fail on `mac`.

- test_custom.py: `test_a_custom_folder_is_added_remembered_and_removed`, `test_a_folder_that_does_not_fit_is_not_added`,
  `test_a_custom_entry_restores_with_its_folder_as_the_model`
- test_weights_folder.py: `test_a_picked_folder_holds_every_model_in_its_own_subfolder`,
  `test_browsing_the_shown_old_model_folder_switches_to_the_layout`,
  `test_the_app_starts_on_the_newest_kiyo_ltx_and_it_needs_only_its_adapter`
- test_settings_area.py: `test_advanced_scrolls_in_a_short_window_and_the_wheel_changes_no_setting` (the LTX strength
  box is hidden)
- test_when_done.py: `test_it_starts_at_do_nothing_and_is_not_stored`, `test_only_a_queue_that_finished_by_itself_acts`
  (`KeyError: 'shutdown'`)

**`weights.NEEDS_ONNX` is False on darwin, so no ONNX/TensorRT files are fetched or kept:**

- test_weights_components.py: `test_upgrade_downloads_only_the_component_and_rollback_keeps_the_old_detector`,
  `test_fresh_install_and_one_folder_for_every_version`, `test_engines_are_kept_per_detector_folder`,
  `test_the_new_detector_is_fetched_once_for_every_model_and_v1_needs_nothing`

## Real Mac differences in the code or its dependencies

**Fixed on `mac`: CUDA-only torch APIs in `ltx.py`'s pinned host memory.** On a clean `main` these six fail because
`torch._C._host_emptyCache` is missing from macOS torch, and `_Prefetch.buffered` touches CUDA after a refused pin.
The `mac` branch adds a no-op stand-in and a CUDA guard, and they pass there:

- test_ltx_map.py: `test_no_buffers_beyond_the_pinning_budget_or_after_a_refusal`, `test_mapped_weights_equal_read_ones`
- test_ltx_small.py: `test_a_parked_module_is_on_the_device_only_inside_with`
- test_ltx_warm_oom.py: `test_other_errors_reload_uncompiled_with_the_same_settings[None]`, `[ltx-v1]` and
  `[ltx-v1.1]`. These only run when the ltx extras are installed.

**OpenCV on macOS ignores `cv2.setNumThreads(1)`** (`getNumThreads()` stays at 18):

- test_blend_mask.py: `test_opencv_threads_are_put_back`

**ffmpeg 8.x and macOS process and pipe behaviour:**

- test_cut_section.py: `test_only_mp4_is_copied` (119 packets instead of 120)
- test_sw_video.py: `test_a_failing_encoder_raises_instead_of_hanging` (does not raise)
- test_apply_app.py: `test_a_stopped_apply_leaves_nothing_behind[True]` and `[False]` (`BrokenPipeError` in
  `patch.apply` instead of a clean stop)
- test_mux.py: `test_a_live_set_that_fails_does_not_cost_the_restore[removed]` (**flaky**: it fails in about half the
  runs)
