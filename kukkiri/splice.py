from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from kukkiri.errors import Explained, FFmpegError, NotEnoughDisk
from kukkiri.tools import tool

MERGE_GAP_S = 2.0
CUT_MARGIN_S = 0.5
FADE_S = 0.25
PART_BITRATE_SCALE = 3
PART_MIN_BITRATE = 20_000_000
QP = 16
TIME_EPS = 1e-6


class SpliceMismatch(Explained):
    pass


def parse_section(text: str) -> tuple[str, str | None]:
    start, plus, duration = text.strip().partition("+")
    start, duration = start.strip() or "0", duration.strip() or None
    if plus and duration is None:
        raise ValueError(f"no duration after the '+': {text}")
    for t in (start, duration):
        if t is not None and not seconds(t) >= 0:
            raise ValueError(f"not a time: {t}")
    if duration is not None and not seconds(duration) > 0:
        raise ValueError(f"the duration must be more than 0: {text}")
    return start, duration


def seconds(text: str) -> float:
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def merge(ranges: list[tuple[float, float]], gap: float = MERGE_GAP_S) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(ranges):
        if out and a - out[-1][1] < gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def fade_s() -> float:
    try:
        return max(0.0, float(os.environ.get("KUKKIRI_SPLICE_FADE", FADE_S)))
    except ValueError:
        return FADE_S


def cut_margin(fade: float | None = None) -> float:
    return max(CUT_MARGIN_S, 2 * (fade_s() if fade is None else fade))


def ramp(n: int) -> list[float]:
    return [0.5 - 0.5 * math.cos(math.pi * (j + 0.5) / n) for j in range(n)]


def clock(t: float) -> str:
    t = max(0.0, round(t, 1))
    h, m, s = int(t // 3600), int(t // 60 % 60), t % 60
    return f"{h}:{m:02d}:{s:04.1f}" if h else f"{m}:{s:04.1f}"


def _ffprobe(video: Path, *what: str) -> dict:
    proc = subprocess.run([tool("ffprobe"), "-v", "error", *what, "-of", "json", str(video)], capture_output=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe could not read {Path(video).name}: {proc.stderr.strip()[-300:]}")
    return json.loads(proc.stdout or "{}", strict=False)


def stream(video: Path) -> dict:
    from kukkiri.video_io import probe

    info = probe(video)
    j = _ffprobe(video, "-select_streams", "v:0", "-show_entries", "stream=codec_name,r_frame_rate,start_time:format=start_time"
                 ":format_tags=comment")
    s, f = (j.get("streams") or [{}])[0], j.get("format") or {}
    num, _, den = str(s.get("r_frame_rate") or "0/1").partition("/")
    info["rate"] = Fraction(int(num), int(den or 1)) if num.isdigit() and (den or "1").isdigit() and int(den or 1) else None
    info["codec"] = s.get("codec_name") or ""
    info["start"] = float(f.get("start_time") or 0.0)
    info["video_start"] = float(s.get("start_time") or info["start"])
    info["comment"] = (f.get("tags") or {}).get("comment") or ""
    if not info["nb_frames"]:
        c = _ffprobe(video, "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets")
        info["nb_frames"] = int((c.get("streams") or [{}])[0].get("nb_read_packets") or 0)
    return info


def _same_rate(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-3 * max(a, b)


def frame_index(original: Path, at: float, fps: float, info: dict | None = None) -> int | None:
    from kukkiri.video_io import _packet_times

    info = info or stream(original)
    first, t = info["video_start"] - TIME_EPS, info["start"] + at - TIME_EPS
    hit = next((p for p in _packet_times(Path(original)) if p >= first and p >= t), None)
    return None if hit is None else math.floor((hit - info["video_start"]) * fps + 0.5 + TIME_EPS)


def part_bitrate(prev: Path) -> int:
    from kukkiri.video_io import probe

    return max(PART_BITRATE_SCALE * int(probe(prev).get("bit_rate") or 0), PART_MIN_BITRATE)


def output_codec(info: dict) -> str:
    from kukkiri.video_io import ENCODE_MAX_SIDE

    if info.get("codec") in ("h264", "hevc"):
        return info["codec"]
    return "hevc" if max(info["width"], info["height"]) > ENCODE_MAX_SIDE else "h264"


def _rate_hint(part: float, prev: float) -> str:
    if part < prev:
        return "kiyo-ltx restores videos above 30 fps at 30 fps: add --keep-fps (in the app: Advanced, keep the frame rate)"
    return "it was restored at 30 fps by kiyo-ltx: restore the parts with a kiyo-ltx model, without --keep-fps"


def plan(prev: Path, sections: list[tuple], original: Path, fade: float = 0.0) -> tuple[dict, list[tuple[int, int, int, int, int, Path]]]:
    prev, original = Path(prev), Path(original)
    info = stream(prev)
    fps = float(info["rate"] or info["fps"])
    orig = stream(original)
    length, want = info["nb_frames"] / fps, orig["video_duration"] or orig["duration"]
    if info["nb_frames"] and want and abs(length - want) > max(3 / fps, 0.5):
        raise SpliceMismatch(f"{prev.name} is {length:.1f} s long and {original.name} {want:.1f} s: it is not a whole "
                             f"restore of {original.name}")
    out = []
    for path, begins, until, *more in sections:
        start = more[0] if more and more[0] is not None else begins
        p = stream(Path(path))
        rate = float(p["rate"] or p["fps"])
        if (p["width"], p["height"]) != (info["width"], info["height"]):
            raise SpliceMismatch(f"the part from {clock(begins)} is {p['width']}x{p['height']} and {prev.name} "
                                 f"{info['width']}x{info['height']}: restore the parts at the same size as {prev.name} "
                                 "(with or without --max-1080p, as it was)")
        if not _same_rate(rate, fps):
            raise SpliceMismatch(f"the part from {clock(begins)} is {rate:.3f} fps and {prev.name} {fps:.3f} fps: "
                                 + _rate_hint(rate, fps))
        at = frame_index(original, begins, fps, orig)
        if at is None or at >= info["nb_frames"]:
            raise SpliceMismatch(f"the part from {clock(begins)} starts after the end of {prev.name}")
        seam = at if start <= begins else frame_index(original, start, fps, orig)
        seam = info["nb_frames"] if seam is None else max(at, seam)
        have = min(at + p["nb_frames"], info["nb_frames"])
        stop = None if until is None else frame_index(original, until, fps, orig)
        stop = have if stop is None else min(stop, have)
        seam = min(seam, stop)
        lo = max(at, seam - round(fade * fps)) if seam > 0 else seam
        hi = stop
        if until is not None and fade and stop < info["nb_frames"]:
            tail = frame_index(original, until + min(fade, cut_margin(fade) / 2), fps, orig)
            hi = min(stop + round(fade * fps), have, info["nb_frames"] if tail is None else tail)
        out.append((at, lo, seam, stop, max(stop, hi), Path(path)))
    out.sort(key=lambda r: r[0])
    for k in range(len(out) - 1):
        (at, lo, a, e, hi, path), nxt = out[k], out[k + 1]
        if nxt[0] < e:
            raise SpliceMismatch(f"the parts at {clock(a / fps)} and {clock(nxt[2] / fps)} overlap")
        out[k] = (at, lo, a, e, min(hi, nxt[0]), path)
        out[k + 1] = (nxt[0], max(nxt[1], out[k][4]), *nxt[2:])
    return info, out


def _reader(video: Path, ffmpeg: str) -> list[str]:
    from kukkiri.video_io import frame_rate_mode

    return [ffmpeg, "-loglevel", "error", "-nostdin", "-noautorotate", "-i", str(video), "-map", "0:v:0",
            *frame_rate_mode(ffmpeg, "passthrough"), "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]


def _fill(stream, view: memoryview) -> bool:
    got = 0
    while got < len(view):
        k = stream.readinto(view[got:])
        if not k:
            return False
        got += k
    return True


def _tail(err) -> str:
    err.seek(0)
    return err.read().decode(errors="replace")[-1000:].strip()


def _note(info: dict, parts: list[tuple[int, int, int, int, int, Path]], fps: float) -> str:
    made = stream(parts[0][5])["comment"] if parts else ""
    made = made[len("restored with "):] if made.startswith("restored with ") else made
    spans = ", ".join(f"{clock(a / fps)}-{clock(e / fps)}" for _, _, a, e, _, _ in parts)
    note = f"{spans} restored again" + (f" with {made}" if made else "")
    return "; ".join(t for t in (info["comment"], note) if t)


def _blend(a: memoryview, b: memoryview, w: float):
    import numpy as np

    k = int(round(w * 256))
    x, y = np.frombuffer(a, np.uint8).astype(np.uint16), np.frombuffer(b, np.uint8).astype(np.uint16)
    return ((x * (256 - k) + y * k + 128) >> 8).astype(np.uint8)


def splice(prev: Path, sections: list[tuple], dst: Path, original: Path, ffmpeg: str = "ffmpeg", bitrate: int | None = None,
           subtitles: Path | None = None, progress=None, fade: float | None = None) -> tuple[int, int]:
    from kukkiri.mux import LiveMuxer, fragment_idr_period
    from kukkiri.patch import colour_tags
    from kukkiri.video_io import encoder_args, frame_rate_mode

    prev, dst = Path(prev), Path(dst)
    info, parts = plan(prev, sections, original, fade_s() if fade is None else fade)
    w, h, n_prev = info["width"], info["height"], info["nb_frames"]
    fps = float(info["rate"] or info["fps"])
    if not n_prev:
        raise SpliceMismatch(f"{prev.name} has no video frames")
    dst.parent.mkdir(parents=True, exist_ok=True)
    need, free = 2 * prev.stat().st_size + (1 << 30), shutil.disk_usage(dst.parent).free
    if free < need:
        raise NotEnoughDisk(f"putting the parts in needs about {need / 1e9:.0f} GB free next to {dst.name} "
                            f"({free / 1e9:.0f} GB free)")
    over = dst.exists() and dst.resolve() == prev.resolve()
    out = dst.with_name(f"{dst.stem}.splicing{dst.suffix}") if over else dst
    existed, closed = out.exists(), False
    codec = output_codec(info)
    rate = bitrate or int(info.get("bit_rate") or 0) or None
    idr = fragment_idr_period(fps)
    mux = LiveMuxer(prev, out, fps, n_prev / fps, ffmpeg=ffmpeg, sar=info.get("sar"), size=(w, h),
                    rotation=info.get("rotation", 0), codec=codec, subtitles=subtitles, comment=_note(info, parts, fps))
    enc = [ffmpeg, "-loglevel", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r",
           f"{fps:.6f}", "-i", "-", *frame_rate_mode(ffmpeg, "passthrough"), *encoder_args(codec, QP, rate),
           *colour_tags(prev), "-bf", "0", *(["-g", str(idr)] if idr else []), "-f", codec, "-"]
    errs = [tempfile.TemporaryFile() for _ in range(3)]
    size = w * h * 3 // 2
    buf, part_buf = bytearray(size), bytearray(size)
    view, part_view = memoryview(buf), memoryview(part_buf)
    procs: list[subprocess.Popen] = []
    cur = None
    replaced = read = 0
    want = sum(hi - at for at, _, _, _, hi, _ in parts)
    try:
        procs.append(subprocess.Popen(enc, stdin=subprocess.PIPE, stdout=mux.stdin, stderr=errs[0]))
        procs.append(subprocess.Popen(_reader(prev, ffmpeg), stdout=subprocess.PIPE, stderr=errs[1], bufsize=0))
        todo, i, (lo, a, e, hi), ups, downs = list(parts), 0, (0, 0, 0, 0), [], []
        while _fill(procs[1].stdout, view):
            if cur is None and todo and i == todo[0][0]:
                _, lo, a, e, hi, path = todo.pop(0)
                ups, downs = ramp(a - lo), ramp(hi - e)
                errs[2].seek(0)
                errs[2].truncate()
                cur = subprocess.Popen(_reader(path, ffmpeg), stdout=subprocess.PIPE, stderr=errs[2], bufsize=0)
            frame = view
            if cur is not None:
                if i < hi and _fill(cur.stdout, part_view):
                    read += 1
                    if a <= i < e:
                        frame = part_view
                        replaced += 1
                    elif lo <= i < a:
                        frame = _blend(view, part_view, ups[i - lo])
                    elif e <= i < hi:
                        frame = _blend(view, part_view, 1 - downs[i - e])
                else:
                    cur.kill()
                    cur.wait()
                    cur = None
            procs[0].stdin.write(frame)
            i += 1
            if cur is not None and i >= hi:
                cur.kill()
                cur.wait()
                cur = None
            if progress and (i % 30 == 0 or i == n_prev):
                progress(i, n_prev)
        if procs[1].wait() != 0:
            raise FFmpegError(f"could not read {prev.name}: {_tail(errs[1])}")
        if i != n_prev:
            raise SpliceMismatch(f"{prev.name} gave {i} frames where it holds {n_prev}")
        if read != want:
            raise SpliceMismatch(f"the restored parts gave {read} frames where they hold {want}"
                                 + (f": {_tail(errs[2])}" if _tail(errs[2]) else ""))
        procs[0].stdin.close()
        if procs[0].wait() != 0:
            raise FFmpegError(f"could not encode the spliced video ({procs[0].returncode}): {_tail(errs[0])}")
        mux.close()
        closed = True
        got = stream(out)["nb_frames"]
        if got != n_prev:
            raise SpliceMismatch(f"{out.name} came out with {got} frames where {prev.name} has {n_prev}")
        if over:
            os.replace(out, dst)
    except BaseException as e:
        died = False
        if isinstance(e, OSError) and procs:
            try:
                died = procs[0].wait(timeout=5) != 0
            except subprocess.TimeoutExpired:
                pass
        for p in procs + ([cur] if cur is not None else []):
            p.kill()
        mux.kill()
        if closed or not existed:
            out.unlink(missing_ok=True)
        if died:
            raise FFmpegError(f"could not encode the spliced video: {_tail(errs[0])}") from e
        raise
    finally:
        for p in procs + ([cur] if cur is not None else []):
            p.wait()
            for s in (p.stdin, p.stdout):
                if s is not None and not s.closed:
                    s.close()
        for f in errs:
            f.close()
    return n_prev, replaced
