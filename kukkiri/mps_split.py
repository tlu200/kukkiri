from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time

import torch

logger = logging.getLogger(__name__)

# macOS aborts a Metal command buffer that holds the GPU too long while the display needs it ("Impacting
# Interactivity"). PyTorch MPS does not raise: the aborted work's outputs are simply never written (NaN or stale
# memory). PyTorch also queues every op into one command buffer until something synchronises. So on MPS kiyo-ltx
# splits its big ops into pieces of about 10 ms on an M5 Max (about 60 ms on an M2 Max) and commits each piece.
LINEAR_MACS = 2**36
ATTENTION_MACS = 2**37
CONV_MACS = 2**35
NCDHW_CONV = 4
ELEMENTS = 2**25
PACE_BYTES = 2**29
MIN_ROWS = 16
MIN_QUERIES = 64
MIN_CHANNELS = 8

STEP_LIMIT = 64.0
POOL_DIV = 24
SIMILAR_DB = 27.0
RETRIES = 2
LOG_GRACE_S = 0.5

_event = None
_wait: tuple[bool, float] | None = None


VAE_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _chip() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _no_bf16() -> str:
    chip = _chip()
    m = re.match(r"Apple M(\d+)", chip)
    return chip if m and int(m.group(1)) <= 2 else ""


def vae_dtype() -> tuple[torch.dtype, str]:
    # The M1 and M2 GPUs have no native bf16: there the LTX VAE runs 4x slower in bf16 than in fp16, and its long
    # convolutions are what macOS aborts. fp16 (with fp32 norms) gives the same output there and on an M5 Max.
    name = os.environ.get("KUKKIRI_LTX_VAE_DTYPE", "").lower()
    if name in VAE_DTYPES:
        return VAE_DTYPES[name], f"KUKKIRI_LTX_VAE_DTYPE={name}"
    chip = _no_bf16()
    if chip:
        return torch.float16, f"{chip} has no native bf16"
    return torch.bfloat16, ""


INT8_MODES = ("pack", "dense", "fp16")


def int8_mode() -> tuple[str, str]:
    # At kiyo-ltx's 6656 rows torch._weight_int8pack_mm reaches about 15 TFLOPS on an M5 Max, a dequantised bf16
    # matmul 45-55. An M2 Max has no fast bf16 matmul (int8pack 7.5, dequantised bf16 5), but a dequantised fp16 one
    # reaches about 9: with fp16 attention its steps go from 36 to 29 s, with the same output (46-47 dB).
    name = os.environ.get("KUKKIRI_MPS_INT8", "").lower()
    if name in INT8_MODES:
        return name, f"KUKKIRI_MPS_INT8={name}"
    chip = _no_bf16()
    return ("fp16", f"{chip} has no fast bf16 matmul") if chip else ("dense", "")


def scale() -> float:
    return float(os.environ.get("KUKKIRI_MPS_SPLIT", "1"))


def commit(t=None):
    global _event, _wait
    if _wait is None:
        _wait = (os.environ.get("KUKKIRI_MPS_COMMIT", "event") == "sync", float(os.environ.get("KUKKIRI_MPS_IDLE_MS", "0")) / 1000)
    if _wait[0]:
        torch.mps.synchronize()
        if _wait[1]:
            time.sleep(_wait[1])
        return t
    if _event is None:
        _event = torch.mps.Event()
    _event.record()
    return t


def _format(x: torch.Tensor) -> torch.memory_format:
    cl = x.ndim == 5 and not x.is_contiguous() and x.is_contiguous(memory_format=torch.channels_last_3d)
    return torch.channels_last_3d if cl else torch.contiguous_format


def _rows(m: torch.nn.Module, per_row: int, s: float) -> None:
    fwd = m.forward
    n = max(MIN_ROWS, int(LINEAR_MACS * s) // max(1, per_row))

    def call(x):
        rows = x.reshape(-1, x.shape[-1])
        if rows.shape[0] <= n:
            return commit(fwd(x))
        y = torch.cat([commit(fwd(part)) for part in rows.split(n)])
        return y.reshape(*x.shape[:-1], y.shape[-1])

    m.forward = call


def _dense(m: torch.nn.Module) -> bool:
    return type(m).__name__ == "Int8Linear" and getattr(m, "MPS_MODE", "pack") != "pack" and callable(getattr(m, "dequantized", None))


def _dequantized_rows(m: torch.nn.Module, per_row: int, s: float) -> None:
    # Dequantise once per call, then split the rows: splitting outside forward would dequantise for every piece.
    fwd = m.forward
    n = max(MIN_ROWS, int(LINEAR_MACS * s) // max(1, per_row))

    def call(x):
        rows = x.reshape(-1, x.shape[-1])
        if rows.shape[0] <= n:
            return commit(fwd(x))
        w = m.dequantized(x.dtype)
        y = torch.cat([commit(fwd(part, w)) for part in rows.split(n)])
        return y.reshape(*x.shape[:-1], y.shape[-1])

    m.forward = call


def _attention(fn, s: float):
    def call(q, k, v, heads, *mask):
        n = max(MIN_QUERIES, int(ATTENTION_MACS * s) // max(1, k.shape[1] * q.shape[-1]))
        nq = q.shape[1]
        if nq <= n:
            return commit(fn(q, k, v, heads, *mask))
        out = []
        for i in range(0, nq, n):
            m = tuple(t[..., i : i + n, :] if torch.is_tensor(t) and t.ndim >= 2 and t.shape[-2] == nq else t for t in mask)
            out.append(commit(fn(q[:, i : i + n], k, v, heads, *m)))
        return torch.cat(out, 1)

    return call


def _ncdhw_input(m, args):
    x = args[0]
    return (x.contiguous(), *args[1:]) if torch.is_tensor(x) and x.ndim == 5 and not x.is_contiguous() else None


def vae_ncdhw(*vae: torch.nn.Module) -> int:
    # MPS runs Conv3d 8-15x slower when the input or the weight is channels_last_3d (bf16 about 5-6 against 30-55
    # TFLOPS on an M5 Max, fp32 0.9 against 11-15), and ltx_core loads the VAE weights channels_last_3d. With
    # contiguous weights the activations follow (ltx_core allocates them like the conv weight).
    if os.environ.get("KUKKIRI_MPS_VAE_NCDHW", "1") == "0":
        return 0
    n = 0
    for root in vae:
        for m in root.modules():
            if isinstance(m, torch.nn.Conv3d):
                m.weight.data = m.weight.data.contiguous()
                m.register_forward_pre_hook(_ncdhw_input)
                n += 1
    return n


def _conv(conv: torch.nn.Conv3d, s: float) -> None:
    fwd = conv.forward
    fast = conv.weight.is_contiguous() and conv.weight.element_size() == 2
    budget = int(CONV_MACS * s * (NCDHW_CONV if fast else 1))
    kt, dt = conv.kernel_size[0], conv.dilation[0]
    reach = dt * (kt - 1)
    in_time = conv.stride[0] == 1 and not isinstance(conv.padding, str) and conv.padding[0] == 0
    per_px = conv.in_channels // conv.groups * conv.out_channels * kt * conv.kernel_size[1] * conv.kernel_size[2]

    def call(x):
        if x.ndim != 5:
            return commit(fwd(x))
        frames = x.shape[2] - reach if in_time else 1
        per_frame = per_px * x.shape[3] * x.shape[4] // (conv.stride[1] * conv.stride[2])
        if frames < 1 or per_frame * frames <= budget:
            return commit(fwd(x))
        nt = max(1, budget // per_frame) if in_time else frames
        cout = conv.out_channels
        nc = cout
        if conv.groups == 1 and per_frame * nt > budget:
            nc = min(cout, max(MIN_CHANNELS, cout * budget // (per_frame * nt) // MIN_CHANNELS * MIN_CHANNELS))
        if nt >= frames and nc >= cout:
            return commit(fwd(x))
        w, b = conv.weight, conv.bias
        out = None
        for t0 in range(0, frames, nt) if in_time else (0,):
            part = x[:, :, t0 : t0 + nt + reach] if in_time else x
            for c0 in range(0, cout, nc):
                y = conv._conv_forward(part, w[c0 : c0 + nc], None if b is None else b[c0 : c0 + nc])
                if out is None:
                    shape = (x.shape[0], cout, frames if in_time else y.shape[2], *y.shape[3:])
                    out = torch.empty(shape, dtype=y.dtype, device=y.device, memory_format=_format(x))
                out[:, c0 : c0 + nc, t0 : t0 + y.shape[2]] = y
                commit()
        return out

    conv.forward = call


def _per_position(m: torch.nn.Module, s: float) -> None:
    fwd = m.forward
    budget = int(ELEMENTS * s)

    def call(x):
        if x.ndim != 5 or x.numel() <= budget or x.shape[2] < 2:
            return commit(fwd(x))
        nt = max(1, budget // (x.numel() // x.shape[2]))
        out = None
        for t0 in range(0, x.shape[2], nt):
            y = fwd(x[:, :, t0 : t0 + nt])
            if out is None:
                out = torch.empty(x.shape, dtype=y.dtype, device=y.device, memory_format=_format(x))
            out[:, :, t0 : t0 + nt] = y
            commit()
        return out

    m.forward = call


def _per_row_cost(m: torch.nn.Module) -> int:
    return max((l.in_features * l.out_features for l in m.modules() if hasattr(l, "in_features") and hasattr(l, "out_features")),
               default=0)


def _commit_hook(m, args, out) -> None:
    commit()


class Pacer(torch.overrides.TorchFunctionMode):

    def __init__(self, budget: int) -> None:
        super().__init__()
        self.budget, self.bytes = budget, 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor) and t.device.type == "mps" and not t._is_view():
                self.bytes += t.numel() * t.element_size()
        if self.bytes > self.budget:
            self.bytes = 0
            commit()
        return out


def paced():
    import contextlib

    s = scale()
    return Pacer(int(PACE_BYTES * s)) if s > 0 else contextlib.nullcontext()


def install(model: torch.nn.Module, *vae: torch.nn.Module) -> bool:
    s = scale()
    if s <= 0:
        return False
    for m in model.modules():
        name = type(m).__name__
        if _dense(m):
            _dequantized_rows(m, _per_row_cost(m), s)
        elif (name == "FeedForward" and not any(map(_dense, m.modules()))) or isinstance(m, torch.nn.Linear) or name in ("Int8Linear", "NvFp4Linear"):
            _rows(m, _per_row_cost(m), s)
        for slot in ("attention_function", "masked_attention_function"):
            fn = getattr(m, slot, None)
            if callable(fn) and not isinstance(fn, torch.nn.Module):
                setattr(m, slot, _attention(fn, s))
    for root in vae:
        for m in root.modules():
            if isinstance(m, torch.nn.Conv3d):
                _conv(m, s)
            elif isinstance(m, torch.nn.SiLU) or (type(m).__name__ == "PixelNorm" and getattr(m, "dim", 1) == 1):
                _per_position(m, s)
            m.register_forward_hook(_commit_hook)
    return True


def check_step(latent: torch.Tensor, step: int) -> None:
    peak = float(latent.detach().abs().amax().float())
    if peak != peak or peak == float("inf"):
        raise RuntimeError(f"kiyo-ltx produced invalid values (NaN) at denoising step {step + 1}")
    if peak > STEP_LIMIT:
        raise RuntimeError(f"kiyo-ltx produced invalid values (latent reached {peak:.3g}) at denoising step {step + 1}")


def similarity_db(out, crops) -> float:
    a = torch.as_tensor(out[::4]) if not torch.is_tensor(out) else out[::4]
    b = torch.as_tensor(crops[::4]) if not torch.is_tensor(crops) else crops[::4]
    n = min(len(a), len(b))
    a, b = (t[:n].detach().to("cpu").float().permute(0, 3, 1, 2) for t in (a, b))
    f = max(1, min(a.shape[-2:]) // POOL_DIV)
    a, b = (torch.nn.functional.avg_pool2d(t, f) for t in (a, b))
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse <= 0 else 10 * float(torch.log10(torch.tensor(255.0**2 / mse)))


class AbortWatch:

    def __init__(self, cmd: list[str] | None = None) -> None:
        self.cmd = cmd or ["/usr/bin/log", "stream", "--style", "compact", "--predicate",
                           f'processIdentifier == {os.getpid()} AND eventMessage CONTAINS[c] "command buffer"']
        self.seen: list[tuple[float, str]] = []
        self.lock = threading.Lock()
        self.proc = None
        self.why = self.last = ""

    def start(self) -> bool:
        try:
            self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         text=True, errors="replace")
        except OSError as e:
            self.why = str(e)
            return False
        threading.Thread(target=self._read, daemon=True).start()
        time.sleep(0.3)
        if self.proc.poll() is not None:
            time.sleep(0.1)
            self.why = self.last or f"exit {self.proc.returncode}"
            return False
        import atexit

        atexit.register(self.stop)
        return True

    def _read(self) -> None:
        for line in self.proc.stdout:
            low = line.lower()
            if "command buffer" in low and ("abort" in low or "error" in low) and "filtering the log" not in low:
                with self.lock:
                    self.seen.append((time.time(), line.strip()))
            elif line.strip():
                self.last = line.strip()

    def since(self, t0: float, grace: float = LOG_GRACE_S) -> str | None:
        if self.proc is None or self.proc.poll() is not None:
            return None
        if grace:
            time.sleep(grace)
        with self.lock:
            hits = [line for t, line in self.seen if t >= t0]
        return hits[0] if hits else None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


_watch: AbortWatch | None = None


def watch() -> AbortWatch | None:
    global _watch
    if _watch is None:
        _watch = AbortWatch()
        if sys.platform != "darwin" or os.environ.get("KUKKIRI_MPS_LOGWATCH", "1") == "0":
            _watch.why = "off"
        elif _watch.start():
            logger.info("kiyo-ltx: watching the system log for GPU work that macOS aborts")
        else:
            logger.info(f"kiyo-ltx: can't watch the system log for aborted GPU work ({_watch.why or 'no log stream'}); "
                        "checking the output only")
    return _watch if _watch.proc is not None and _watch.proc.poll() is None else None


def restore(run, crops, label: str, retries: int | None = None):
    retries = int(os.environ.get("KUKKIRI_MPS_RETRIES", RETRIES)) if retries is None else retries
    w = watch()
    out, bad = None, None
    for attempt in range(retries + 1):
        t0 = time.time()
        out, bad = None, None
        try:
            with paced():
                out = run()
        except RuntimeError as e:
            if "invalid values" not in str(e):
                raise
            bad = str(e).split(":")[0]
        if bad is None and w is not None:
            hit = w.since(t0)
            if hit:
                bad = "macOS aborted GPU work: " + hit[-160:]
        if bad is None:
            db = similarity_db(out, crops)
            if db < SIMILAR_DB:
                bad = f"output doesn't match the input ({db:.1f} dB)"
        if bad is None:
            if attempt:
                logger.warning(f"kiyo-ltx: {label} came out right on try {attempt + 1}")
            return out
        if attempt < retries:
            logger.warning(f"kiyo-ltx: {label} came out wrong on the Apple GPU ({bad}); restoring it again "
                           f"(retry {attempt + 1} of {retries})")
    if out is None:
        raise RuntimeError(f"kiyo-ltx produced invalid values on the Apple GPU for {label} after {retries} retries ({bad}): "
                           "please report this with the log")
    logger.warning(f"kiyo-ltx: {label} still looks wrong after {retries} retries ({bad}); keeping it")
    return out
