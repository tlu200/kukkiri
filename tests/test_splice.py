import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from kukkiri import splice
from kukkiri.video_io import cut_section, probe

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

W, H = 64, 48
INDEX = "lum='32+64*mod(floor(N/pow(4,floor(X/16))),4)':cb=128:cr=128"


def _ff(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", *args], check=True)


def _film(path: Path, seconds=12, rate=30, gop=45, *more) -> Path:
    _ff("-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r={rate}:d={seconds},format=yuv420p,geq={INDEX}", "-f", "lavfi",
        "-i", f"sine=frequency=440:duration={seconds}", "-c:v", "libx264", "-crf", "4", "-g", str(gop), "-keyint_min",
        str(gop), "-sc_threshold", "0", "-bf", "2", "-pix_fmt", "yuv420p", "-c:a", "aac", *more, str(path))
    return path


def _restored(src: Path, out: Path, comment: str, *vf: str) -> Path:
    _ff("-i", str(src), "-map", "0:v:0", "-map", "0:a?", "-vf", ",".join(["lutyuv=u=200", *vf]), "-c:v", "libx264", "-crf",
        "4", "-bf", "0", "-c:a", "copy", "-metadata", f"comment={comment}", str(out))
    return out


def _prev(src: Path, out: Path, *vf: str) -> Path:
    _ff("-i", str(src), "-map", "0", *(["-vf", ",".join(vf)] if vf else []), "-c:v", "libx264", "-crf", "4", "-bf", "0",
        "-c:a", "copy", "-c:s", "copy", "-metadata", "comment=restored with kukkiri 0, kiyo-v4, sensitivity normal", str(out))
    return out


def _frames(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-i", str(path), "-map", "0:v:0", "-fps_mode",
                          "passthrough", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H * W * 3 // 2)


def _index(frames: np.ndarray) -> np.ndarray:
    y = frames[:, : H * W].reshape(-1, H, W).astype(np.float64)
    digits = [np.clip(np.round((y[:, 8:-8, 16 * k + 4 : 16 * k + 12].mean(axis=(1, 2)) - 32) / 64), 0, 3) for k in range(4)]
    return sum(d.astype(int) * 4**k for k, d in enumerate(digits))


def _marked(frames: np.ndarray) -> np.ndarray:
    return frames[:, H * W : H * W + H * W // 4].astype(np.float64).mean(axis=1) > 164


def _cut_and_restore(src: Path, tmp: Path, start: float, duration: float, name: str, *vf: str):
    cut, begins = cut_section(src, tmp / f"{name}.cut.mp4", start, duration + splice.CUT_MARGIN_S)
    return (_restored(cut, tmp / f"{name}.mp4", "restored with kukkiri 0, kiyo-ltx-v1.2, sensitivity high", *vf), begins,
            start + duration)


def test_parts_are_put_in_frame_exactly(tmp_path):
    src = _film(tmp_path / "in.mp4")
    prev = _prev(src, tmp_path / "prev.mp4")
    parts = [_cut_and_restore(src, tmp_path, 2.2, 1.0, "a"), _cut_and_restore(src, tmp_path, 9.0, 1.5, "c"),
             _cut_and_restore(src, tmp_path, 5.4, 0.8, "b")]
    assert parts[0][1] == pytest.approx(1.5) and parts[1][1] == pytest.approx(9.0)
    dst = tmp_path / "out.mp4"
    seen = []
    n, replaced = splice.splice(prev, parts, dst, src, progress=lambda k, t: seen.append(k), fade=0)
    out, before = _frames(dst), _frames(prev)
    assert n == len(before) == len(out) == 360 and seen[-1] == 360
    assert (_index(out) == np.arange(360) % 256).all()
    marked = _marked(out)
    want = np.zeros(360, bool)
    for a, b in ((45, 96), (135, 186), (270, 315)):
        want[a:b] = True
    assert (marked == want).all() and replaced == want.sum()
    diff = np.abs(out[~want].astype(np.int16) - before[~want].astype(np.int16)).mean()
    assert diff < 2
    info, audio = probe(dst), probe(prev)
    assert info["nb_frames"] == 360 and info["fps"] == pytest.approx(30)
    a = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name,duration",
                        "-of", "csv=p=0", str(dst)], capture_output=True, text=True, check=True).stdout.split(",")
    assert a[0] == "aac" and float(a[1]) == pytest.approx(12, abs=0.1)
    comment = splice.stream(dst)["comment"]
    assert comment.startswith("restored with kukkiri 0, kiyo-v4, sensitivity normal; ")
    assert "0:01.5-0:03.2, 0:04.5-0:06.2, 0:09.0-0:10.5 restored again with kukkiri 0, kiyo-ltx-v1.2, sensitivity high" in comment
    assert audio["nb_frames"] == 360


def test_exact_cut_start_and_overwriting_prev(tmp_path):
    src = _film(tmp_path / "in.mkv", 6, 30, 45)
    prev = _prev(src, tmp_path / "prev.mkv")
    cut, begins = cut_section(src, tmp_path / "cut.mp4", 2.01, 1.0 + splice.CUT_MARGIN_S)
    assert begins == pytest.approx(2.01)
    part = _restored(cut, tmp_path / "part.mp4", "restored with kukkiri 0, kiyo-ltx-v1.2")
    splice.splice(prev, [(part, begins, 3.01)], prev, src, fade=0)
    out = _frames(prev)
    assert len(out) == 180 and (_index(out) == np.arange(180)).all()
    assert np.flatnonzero(_marked(out)).tolist() == list(range(61, 91))
    assert not list(tmp_path.glob("*.splicing*"))


def test_stride_two_parts_line_up_with_a_30_fps_restore(tmp_path):
    src = _film(tmp_path / "in.mp4", 6, 60, 90)
    prev = _prev(src, tmp_path / "prev.mp4", "fps=30")
    part = _cut_and_restore(src, tmp_path, 3.2, 1.0, "a", "fps=30")
    assert part[1] == pytest.approx(3.0)
    splice.splice(prev, [part], tmp_path / "out.mp4", src, fade=0)
    out = _frames(tmp_path / "out.mp4")
    assert len(out) == 180 and (_index(out) == (2 * np.arange(180)) % 256).all()
    assert np.flatnonzero(_marked(out)).tolist() == list(range(90, 126))


def _u(frames: np.ndarray) -> np.ndarray:
    return frames[:, H * W : H * W + H * W // 4].astype(np.float64).mean(axis=1)


def test_seams_are_crossfaded_outside_the_asked_range(tmp_path):
    src = _film(tmp_path / "in.mp4", 6, 30, 45)
    prev = _prev(src, tmp_path / "prev.mp4")
    cut, begins = cut_section(src, tmp_path / "cut.mp4", 1.75, 1.25 + splice.cut_margin(0.25))
    assert begins == pytest.approx(1.5)
    part = _restored(cut, tmp_path / "part.mp4", "restored with kukkiri 0, kiyo-ltx-v1.2")
    dst = tmp_path / "out.mp4"
    n, replaced = splice.splice(prev, [(part, begins, 3.0, 2.0)], dst, src, fade=0.25, bitrate=200_000_000)
    out = _frames(dst)
    assert n == len(out) == 180 and replaced == 30 and (_index(out) == np.arange(180)).all()
    r = splice.ramp(8)
    w = np.zeros(180)
    w[52:60], w[60:90], w[90:98] = r, 1.0, [1 - x for x in r]
    assert np.abs(_u(out) - (128 + 72 * w)).max() < 2
    assert "0:02.0-0:03.0 restored again" in splice.stream(dst)["comment"]


def test_a_part_starting_on_its_keyframe_fades_only_at_its_end(tmp_path):
    src = _film(tmp_path / "in.mp4", 6, 30, 45)
    prev = _prev(src, tmp_path / "prev.mp4")
    part = _cut_and_restore(src, tmp_path, 3.0, 1.0, "a")
    splice.splice(prev, [part], tmp_path / "out.mp4", src, fade=0.2, bitrate=200_000_000)
    w = np.zeros(180)
    w[90:120], w[120:126] = 1.0, [1 - x for x in splice.ramp(6)]
    assert np.abs(_u(_frames(tmp_path / "out.mp4")) - (128 + 72 * w)).max() < 2


def test_fade_length_from_the_environment(monkeypatch):
    monkeypatch.setenv("KUKKIRI_SPLICE_FADE", "0.4")
    assert splice.fade_s() == 0.4 and splice.cut_margin() == pytest.approx(0.8)
    monkeypatch.setenv("KUKKIRI_SPLICE_FADE", "0")
    assert splice.fade_s() == 0 and splice.cut_margin() == splice.CUT_MARGIN_S
    monkeypatch.setenv("KUKKIRI_SPLICE_FADE", "x")
    assert splice.fade_s() == splice.FADE_S
    r = splice.ramp(6)
    assert r == sorted(r) and 0 < r[0] < 0.1 and 0.9 < r[-1] < 1 and r[2] + r[3] == pytest.approx(1)


def test_a_part_at_another_frame_rate_is_refused(tmp_path):
    src = _film(tmp_path / "in.mp4", 4, 60, 60)
    prev = _prev(src, tmp_path / "prev.mp4")
    part = _cut_and_restore(src, tmp_path, 1.0, 1.0, "a", "fps=30")
    with pytest.raises(splice.SpliceMismatch, match="--keep-fps"):
        splice.splice(prev, [part], tmp_path / "out.mp4", src)
    assert not (tmp_path / "out.mp4").exists()


def test_a_part_at_another_size_or_a_short_prev_is_refused(tmp_path):
    src = _film(tmp_path / "in.mp4", 4)
    part = _cut_and_restore(src, tmp_path, 1.0, 1.0, "a", "scale=32:24")
    with pytest.raises(splice.SpliceMismatch, match="32x24"):
        splice.splice(_prev(src, tmp_path / "prev.mp4"), [part], tmp_path / "out.mp4", src)
    short = _prev(src, tmp_path / "short.mp4", "trim=end=2")
    with pytest.raises(splice.SpliceMismatch, match="not a whole restore"):
        splice.splice(short, [part], tmp_path / "out.mp4", src)


def test_merge_joins_overlapping_and_nearly_touching_ranges():
    assert splice.merge([(30, 40), (0, 5), (6.5, 9), (38, 45), (60, 61)]) == [(0, 9), (30, 45), (60, 61)]
    assert splice.merge([(0, 5), (7, 9)]) == [(0, 5), (7, 9)]
    assert splice.merge([(0, 10), (2, 3)]) == [(0, 10)]


@pytest.mark.parametrize(("text", "parsed"), [("12:30+0:40", ("12:30", "0:40")), ("90", ("90", None)),
                                             (" 1:02:03.5 + 20 ", ("1:02:03.5", "20")), ("+5", ("0", "5"))])
def test_parse_section(text, parsed):
    assert splice.parse_section(text) == parsed


@pytest.mark.parametrize("text", ["12:30+", "a+5", "5+0", "-3+2", "5+x"])
def test_parse_section_refuses(text):
    with pytest.raises(ValueError):
        splice.parse_section(text)
