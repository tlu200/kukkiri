import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kukkiri import cli, remaster as rm, splice
from test_splice import _ff, _film, _frames, _index, _marked, _prev, _restored

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def _args(tmp_path, prev, *sections, **kw):
    return SimpleNamespace(**{"model": "kiyo-v4", "max_1080p": False, "sensitivity": "high", "keep_fps": False,
                              "full_frame": False, "codec": "h264", "threshold": None, "ffmpeg": "ffmpeg", "previews": False,
                              "weights": str(tmp_path), "into": str(prev), "section": [splice.parse_section(s) for s in sections],
                              "start": None, "duration": None, "bitrate": None, "quality": "same", "input": ["in.mp4"],
                              **kw})


def _fake_remaster(calls):
    def remaster(src, dst, weights, config=None, **kw):
        calls.append((Path(src), config, os.environ.get("KUKKIRI_KEEP_MODELS"), kw.get("subtitles")))
        _restored(Path(src), Path(dst), "restored with kukkiri 0, kiyo-v4, sensitivity high")
        n = splice.stream(Path(dst))["nb_frames"]
        return SimpleNamespace(fps=30.0, output=str(dst), frames_touched=n, frames=n, total_s=0.0)
    return remaster


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(cli, "_small_gpus", lambda args: False)
    monkeypatch.setattr(cli, "_split_gpus", lambda *a: None)


def test_restore_into_merges_near_parts_and_keeps_audio_and_subtitles(tmp_path, monkeypatch, no_gpu, capsys):
    (tmp_path / "subs.srt").write_text("1\n00:00:01,000 --> 00:00:05,000\nhello\n\n2\n00:00:08,000 --> 00:00:11,000\nbye\n")
    film = _film(tmp_path / "film.mp4")
    src = tmp_path / "in.mp4"
    _ff("-i", str(film), "-i", str(tmp_path / "subs.srt"), "-map", "0", "-map", "1", "-c", "copy", "-c:s", "mov_text", str(src))
    prev = _prev(src, tmp_path / "in.kukkiri-kiyo-v4.mp4")
    calls = []
    monkeypatch.setattr(rm, "remaster", _fake_remaster(calls))
    monkeypatch.delenv("KUKKIRI_KEEP_MODELS", raising=False)
    args = _args(tmp_path, prev, "9+1.5", "2.2+1.0", "3.5+0.5")
    dst = cli._into_output(prev, None)
    assert dst.name == "in.kukkiri-kiyo-v4.fixed.mp4"
    assert cli._restore_into(src, dst, args) == 0
    err = capsys.readouterr().err
    assert "restoring 2 parts again, into in.kukkiri-kiyo-v4.mp4" in err and "restored as one" in err and "\ndone: " in err
    assert err.count("part done: ") == 2 and "watch it while" not in err and "subtitles are not kept" not in err
    assert [c[2] for c in calls] == ["1", "1"] and "KUKKIRI_KEEP_MODELS" not in os.environ
    assert all(c[3] is None for c in calls)
    assert calls[0][1].bitrate == pytest.approx(splice.part_bitrate(prev) / 1e6)
    out = _frames(dst)
    assert len(out) == 360 and (_index(out) == np.arange(360) % 256).all()
    want = np.zeros(360, bool)
    want[45:120] = want[270:315] = True
    assert (_marked(out) == want).all()
    kinds = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(dst)],
                           capture_output=True, text=True, check=True).stdout.split()
    assert kinds == ["video", "audio", "subtitle"]
    assert "0:01.5-0:04.0, 0:09.0-0:10.5 restored again with kukkiri 0, kiyo-v4, sensitivity high" in splice.stream(dst)["comment"]


def test_a_part_to_the_end(tmp_path, monkeypatch, no_gpu):
    src = _film(tmp_path / "in.mp4", 6)
    prev = _prev(src, tmp_path / "prev.mp4")
    monkeypatch.setattr(rm, "remaster", _fake_remaster([]))
    assert cli._restore_into(src, tmp_path / "out.mp4", _args(tmp_path, prev, "4.6")) == 0
    out = _frames(tmp_path / "out.mp4")
    assert len(out) == 180 and np.flatnonzero(_marked(out)).tolist() == list(range(135, 180))


def test_a_part_past_the_end_is_refused(tmp_path, monkeypatch, no_gpu):
    src = _film(tmp_path / "in.mp4", 4)
    prev = _prev(src, tmp_path / "prev.mp4")
    monkeypatch.setattr(rm, "remaster", _fake_remaster([]))
    with pytest.raises(cli.Explained, match="only 0:04.0 long"):
        cli._restore_into(src, tmp_path / "out.mp4", _args(tmp_path, prev, "1+1", "5+1"))


def test_prev_frame_rate_and_size_are_matched_before_restoring(tmp_path, monkeypatch, no_gpu, capsys):
    src = _film(tmp_path / "in.mp4", 2, 60, 60)
    full = _prev(src, tmp_path / "full.mp4")
    args = _args(tmp_path, full, "1+0.5", model="kiyo-ltx-v1.2")
    cli._match_prev(src, full, args)
    assert args.keep_fps and "--keep-fps" in capsys.readouterr().err
    args = _args(tmp_path, _prev(src, tmp_path / "half.mp4", "fps=30"), "1+0.5")
    with pytest.raises(splice.SpliceMismatch, match="with a kiyo-ltx model"):
        cli._match_prev(src, Path(args.into), args)
    args = _args(tmp_path, _prev(src, tmp_path / "small.mp4", "scale=32:24"), "1+0.5")
    with pytest.raises(splice.SpliceMismatch, match="32x24"):
        cli._match_prev(src, Path(args.into), args)


def test_prev_at_1080p_restores_the_parts_at_1080p(tmp_path, no_gpu, capsys):
    big = tmp_path / "big.mp4"
    _ff("-f", "lavfi", "-i", "color=c=gray:s=2560x1440:r=30:d=1", "-c:v", "libx264", "-preset", "ultrafast", str(big))
    prev = tmp_path / "prev.mp4"
    _ff("-i", str(big), "-vf", "scale=1920:1080", "-c:v", "libx264", "-preset", "ultrafast", str(prev))
    args = _args(tmp_path, prev, "0+0.5")
    cli._match_prev(big, prev, args)
    assert args.max_1080p and "--max-1080p" in capsys.readouterr().err


def _problem(tmp_path, **kw):
    prev = tmp_path / "prev.mp4"
    prev.write_bytes(b"x")
    a = {"input": [str(tmp_path / "in.mp4")], "start": None, "duration": None, "section": None, "into": None,
         "patch": False, "live": None, "previews": False, "gpus": None, "vr": None, **kw}
    if a["into"] == "PREV":
        a["into"] = str(prev)
    args = SimpleNamespace(**a)
    return cli._sections_problem(args), args


def test_section_arguments(tmp_path):
    why, args = _problem(tmp_path, section=[("12:30", "0:40")])
    assert why is None and (args.start, args.duration, args.section) == ("12:30", "0:40", None)
    why, _ = _problem(tmp_path, section=[("1", "2"), ("5", "2")])
    assert "--section more than once needs --into" in why
    why, _ = _problem(tmp_path, section=[("1", "2")], start="3")
    assert "not both" in why
    why, _ = _problem(tmp_path, into="PREV")
    assert "--into needs the parts" in why
    why, args = _problem(tmp_path, into="PREV", start="1:00", duration="20")
    assert why is None and args.section == [("1:00", "20")] and args.start is None
    why, _ = _problem(tmp_path, into="PREV", section=[("1", "2")], input=["a.mp4", "b.mp4"])
    assert "takes one video" in why
    why, _ = _problem(tmp_path, into=str(tmp_path / "nope.mp4"), section=[("1", "2")])
    assert "not found" in why
    why, _ = _problem(tmp_path, into="PREV", section=[("1", "2")], input=[str(tmp_path / "prev.mp4")])
    assert "not the video itself" in why
    why, _ = _problem(tmp_path, into="PREV", section=[("1", "2")], patch=True, previews=True)
    assert why == "--into does not work with --patch, --previews yet"
    why, _ = _problem(tmp_path, into="PREV", section=[("1", "2"), ("5", None)])
    assert why is None


def test_section_parses_on_the_command_line(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "_restore", lambda args: seen.update(vars(args)) or 0)
    with pytest.raises(SystemExit):
        cli.main(["restore", "in.mp4", "--section", "12:30+0:40", "--section", "25:10", "--into", "p.mp4"])
    assert seen["section"] == [("12:30", "0:40"), ("25:10", None)] and seen["into"] == "p.mp4"
    with pytest.raises(SystemExit) as e:
        cli.main(["restore", "in.mp4", "--section", "12:30+"])
    assert e.value.code == 2
