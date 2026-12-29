import logging
import sys

import numpy as np
import pytest
import torch

from kukkiri import mps_split


@pytest.fixture
def commits(monkeypatch):
    n = []
    monkeypatch.setattr(mps_split, "commit", lambda t=None: (n.append(1), t)[1])
    monkeypatch.setattr(mps_split, "_watch", None)
    monkeypatch.setenv("KUKKIRI_MPS_LOGWATCH", "0")
    return n


def test_attention_chunks_match(commits):
    attention = pytest.importorskip("ltx_core.model.transformer.attention")
    torch.manual_seed(0)
    fn = attention.PytorchAttention()
    q, k, v = (torch.randn(1, 300, 64) for _ in range(3))
    mask = torch.randn(1, 300, 300)
    chunked = mps_split._attention(fn, 1e-9)
    assert torch.allclose(chunked(q, k, v, 4), fn(q, k, v, 4), atol=1e-5)
    assert len(commits) == 5
    assert torch.allclose(chunked(q, k, v, 4, mask), fn(q, k, v, 4, mask), atol=1e-5)
    key_mask = torch.randn(1, 1, 300)
    assert torch.allclose(chunked(q, k, v, 4, key_mask), fn(q, k, v, 4, key_mask), atol=1e-5)
    commits.clear()
    whole = mps_split._attention(fn, 1.0)
    assert torch.allclose(whole(q, k, v, 4), fn(q, k, v, 4))
    assert len(commits) == 1


@pytest.mark.parametrize("stride,mode,cl", [(1, "zeros", False), (1, "replicate", True), (2, "zeros", False)])
def test_conv_chunks_match(commits, stride, mode, cl):
    torch.manual_seed(0)
    conv = torch.nn.Conv3d(8, 24, 3, stride=stride, padding=(0, 1, 1), padding_mode=mode)
    x = torch.randn(1, 8, 11, 12, 10)
    if cl:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    want = conv(x)
    mps_split._conv(conv, 1e-9)
    got = conv(x)
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-5)
    assert len(commits) == (1 if stride == 2 else 9) * 3
    assert got.is_contiguous(memory_format=torch.channels_last_3d) == cl


def test_small_conv_is_whole(commits):
    conv = torch.nn.Conv3d(4, 4, 3, padding=(0, 1, 1))
    x = torch.randn(1, 4, 5, 6, 6)
    want = conv(x)
    mps_split._conv(conv, 1.0)
    assert torch.equal(conv(x), want)
    assert len(commits) == 1


def test_vae_ncdhw(commits, monkeypatch):
    torch.manual_seed(0)
    vae = torch.nn.Sequential(torch.nn.Conv3d(8, 8, 3, padding=(0, 1, 1)), torch.nn.SiLU())
    vae[0].weight.data = vae[0].weight.data.contiguous(memory_format=torch.channels_last_3d)
    x = torch.randn(1, 8, 6, 5, 5).contiguous(memory_format=torch.channels_last_3d)
    want = vae(x)
    monkeypatch.setenv("KUKKIRI_MPS_VAE_NCDHW", "0")
    assert mps_split.vae_ncdhw(vae) == 0 and not vae[0].weight.is_contiguous()
    monkeypatch.delenv("KUKKIRI_MPS_VAE_NCDHW")
    assert mps_split.vae_ncdhw(vae) == 1 and vae[0].weight.is_contiguous()
    got = vae(x)
    assert got.is_contiguous() and torch.allclose(got, want, atol=1e-5)
    half = torch.nn.Conv3d(8, 8, 3, padding=(0, 1, 1)).to(torch.bfloat16)
    per_frame = 8 * 8 * 27 * 25
    mps_split._conv(half, per_frame * 2.5 / mps_split.CONV_MACS / mps_split.NCDHW_CONV)
    half(torch.randn(1, 8, 6, 5, 5, dtype=torch.bfloat16))
    assert len(commits) == 2


def test_per_position_chunks_match(commits):
    norm = pytest.importorskip("ltx_core.model.common.normalization")
    torch.manual_seed(0)
    x = torch.randn(1, 6, 9, 5, 5)
    for m in (norm.PixelNorm(), torch.nn.SiLU()):
        want = m(x)
        mps_split._per_position(m, 1e-9)
        assert torch.allclose(m(x), want, atol=1e-6)
    assert len(commits) == 18


def test_rows_chunks_match(commits):
    torch.manual_seed(0)
    lin = torch.nn.Linear(32, 48)
    x = torch.randn(2, 50, 32)
    want = lin(x)
    mps_split._rows(lin, 32 * 48, 1e-9)
    got = lin(x)
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-6)
    assert len(commits) == 7


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="the int8 matmul that splits exactly is MPS only")
def test_int8_linear_rows_match(commits):
    ltx = pytest.importorskip("kukkiri.ltx")
    torch.manual_seed(0)
    lin = ltx.Int8Linear(64, 32, True)
    lin.weight = torch.randint(-127, 127, (32, 64), dtype=torch.int8)
    lin.weight_scale = torch.rand(32) / 100
    lin.bias = torch.nn.Parameter(torch.randn(32, dtype=torch.bfloat16), False)
    lin.to("mps")
    x = torch.randn(1, 100, 64, dtype=torch.bfloat16, device="mps")
    want = lin(x)
    mps_split._rows(lin, 64 * 32, 1e-9)
    assert torch.equal(lin(x), want)
    assert len(commits) == 7


class Int8Linear(torch.nn.Module):
    MPS_MODE = "dense"

    def __init__(self, i, o):
        super().__init__()
        self.in_features, self.out_features = i, o
        self.weight = torch.randint(-127, 127, (o, i), dtype=torch.int8)
        self.weight_scale = torch.rand(o) / 100
        self.dequants = 0

    def dequantized(self, dtype):
        self.dequants += 1
        return self.weight.to(dtype) * self.weight_scale.to(dtype)[:, None]

    def forward(self, x, dense=None):
        return x @ (self.dequantized(x.dtype) if dense is None else dense).t()


def test_dequantized_rows_dequantize_once(commits):
    torch.manual_seed(0)
    lin = Int8Linear(64, 32)
    x = torch.randn(2, 50, 64)
    want = lin(x)
    lin.dequants = 0
    mps_split._dequantized_rows(lin, 64 * 32, 1e-9)
    got = lin(x)
    assert got.shape == want.shape and torch.allclose(got, want, atol=1e-6)
    assert lin.dequants == 1 and len(commits) == 7
    commits.clear()
    whole = Int8Linear(64, 32)
    mps_split._dequantized_rows(whole, 64 * 32, 1.0)
    whole(x)
    assert len(commits) == 1


def test_install_dense_feed_forward(commits, monkeypatch):
    class FeedForward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(Int8Linear(8, 32), torch.nn.GELU(), Int8Linear(32, 8))

        def forward(self, x):
            return self.net(x)

    ff = FeedForward()
    x = torch.randn(1, 40, 8)
    want = ff(x)
    monkeypatch.setattr(mps_split, "LINEAR_MACS", 32 * 8 * 16)
    monkeypatch.setenv("KUKKIRI_MPS_SPLIT", "1")
    assert mps_split.install(ff)
    assert "forward" not in vars(ff) and "forward" in vars(ff.net[0]) and "forward" in vars(ff.net[2])
    ff.net[0].dequants = ff.net[2].dequants = 0
    assert torch.allclose(ff(x), want, atol=1e-5)
    assert ff.net[0].dequants == ff.net[2].dequants == 1
    assert len(commits) == 2 * 3


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="the dequantised and packed int8 paths are MPS only")
def test_int8_linear_dequantized_matches_pack(monkeypatch):
    ltx = pytest.importorskip("kukkiri.ltx")
    torch.manual_seed(0)
    lin = ltx.Int8Linear(256, 128, True)
    lin.weight = torch.randint(-127, 127, (128, 256), dtype=torch.int8)
    lin.weight_scale = torch.rand(128) / 100
    lin.bias = torch.nn.Parameter(torch.randn(128, dtype=torch.bfloat16), False)
    lin.to("mps")
    x = torch.randn(1, 300, 256, dtype=torch.bfloat16, device="mps")
    monkeypatch.setattr(ltx.Int8Linear, "MPS_MODE", "pack")
    pack = lin(x).float()
    for mode, dtype in (("dense", torch.bfloat16), ("fp16", torch.float16)):
        monkeypatch.setattr(ltx.Int8Linear, "MPS_MODE", mode)
        assert lin.dequantized(torch.bfloat16).dtype == dtype
        y = lin(x)
        assert y.dtype == torch.bfloat16 and y.shape == (1, 300, 128)
        assert (y.float() - pack).abs().max() <= 0.02 * pack.abs().max()
        assert torch.equal(lin(x, lin.dequantized(torch.bfloat16)), y)


def test_install_and_off(commits, monkeypatch):
    class FeedForward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.GELU(), torch.nn.Linear(32, 8))

        def forward(self, x):
            return self.net(x)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ff = FeedForward()
            self.attention_function = lambda q, k, v, heads: v

    model, vae = Block(), torch.nn.Sequential(torch.nn.Conv3d(3, 4, 3, padding=(0, 1, 1)), torch.nn.SiLU())
    monkeypatch.setenv("KUKKIRI_MPS_SPLIT", "0")
    assert not mps_split.install(model, vae)
    assert "forward" not in vars(model.ff)
    monkeypatch.setenv("KUKKIRI_MPS_SPLIT", "1")
    assert mps_split.install(model, vae)
    assert "forward" in vars(model.ff) and "forward" in vars(model.ff.net[0]) and "forward" in vars(vae[0])
    x = torch.randn(1, 5, 8)
    assert model.ff(x).shape == x.shape
    assert model.attention_function(x, x, x, 1) is x
    commits.clear()
    vae(torch.randn(1, 3, 6, 4, 4))
    assert len(commits) >= 3


def test_check_step():
    mps_split.check_step(torch.randn(1, 10, 4), 0)
    with pytest.raises(RuntimeError, match="invalid values.*NaN.*step 1"):
        mps_split.check_step(torch.tensor([0.0, float("nan")]), 0)
    with pytest.raises(RuntimeError, match="invalid values.*step 2"):
        mps_split.check_step(torch.tensor([0.0, 1e4]), 1)


def _crops(n=16, hw=96):
    rng = np.random.default_rng(0)
    small = rng.integers(0, 256, (n, hw // 8, hw // 8, 3), dtype=np.uint8)
    return small.repeat(8, 1).repeat(8, 2)


def test_similarity_separates_good_from_garbage():
    crops = _crops()
    noisy = np.clip(crops.astype(np.int16) + np.random.default_rng(1).integers(-20, 20, crops.shape), 0, 255).astype(np.uint8)
    garbage = np.random.default_rng(2).integers(0, 256, crops.shape, dtype=np.uint8)
    assert mps_split.similarity_db(noisy, crops) > 25
    assert mps_split.similarity_db(garbage, crops) < mps_split.SIMILAR_DB
    assert mps_split.similarity_db(torch.from_numpy(crops), torch.from_numpy(crops)) == 99.0


def test_restore_retries_garbage_then_succeeds(commits, caplog):
    crops = _crops()
    garbage = np.random.default_rng(2).integers(0, 256, crops.shape, dtype=np.uint8)
    outs = [garbage, crops]
    with caplog.at_level(logging.WARNING):
        got = mps_split.restore(lambda: outs.pop(0), crops, "frames 0-95")
    assert got is crops and not outs
    assert "frames 0-95 came out wrong" in caplog.text and "retry 1 of 2" in caplog.text


def test_restore_retries_nan(commits, caplog):
    crops = _crops()
    calls = []

    def run():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("kiyo-ltx produced invalid values (NaN) at denoising step 1")
        return crops

    with caplog.at_level(logging.WARNING):
        assert mps_split.restore(run, crops, "frames 84-179") is crops
    assert len(calls) == 3 and "retry 2 of 2" in caplog.text


def test_restore_gives_up(commits, caplog):
    crops = _crops()

    def nan():
        raise RuntimeError("kiyo-ltx produced invalid values (NaN): please report this with the log")

    with pytest.raises(RuntimeError, match="after 2 retries"):
        mps_split.restore(nan, crops, "clip")
    garbage = np.random.default_rng(2).integers(0, 256, crops.shape, dtype=np.uint8)
    with caplog.at_level(logging.WARNING):
        assert mps_split.restore(lambda: garbage, crops, "clip", retries=1) is garbage
    assert "still looks wrong after 1 retries" in caplog.text
    with pytest.raises(RuntimeError, match="other"):
        mps_split.restore(lambda: (_ for _ in ()).throw(RuntimeError("other")), crops, "clip")


def test_restore_retries_on_logged_abort(commits, monkeypatch, caplog):
    crops = _crops()

    class Watch:
        hits = ["Python: (Metal) Execution of the command buffer was aborted ... Impacting Interactivity"]

        def since(self, t0):
            return self.hits.pop() if self.hits else None

    monkeypatch.setattr(mps_split, "watch", lambda: Watch())
    with caplog.at_level(logging.WARNING):
        assert mps_split.restore(lambda: crops, crops, "clip") is crops
    assert "macOS aborted GPU work" in caplog.text and "came out right on try 2" in caplog.text


def test_abort_watch_reads_lines():
    script = ("import sys, time\n"
              "print('Filtering the log data using \"command buffer\"', flush=True)\n"
              "time.sleep(0.5)\n"
              "print('2026-12-27 15:07:59.1 E Python[1:2] (Metal) Execution of the command buffer was aborted due to an "
              "error during execution. Impacting Interactivity', flush=True)\n"
              "time.sleep(30)\n")
    w = mps_split.AbortWatch([sys.executable, "-c", script])
    import time

    t0 = time.time()
    assert w.start()
    try:
        assert w.since(t0, grace=1.0) is not None and "Impacting Interactivity" in w.since(t0, grace=0)
        assert w.since(time.time() + 1, grace=0) is None
    finally:
        w.stop()


def test_abort_watch_reports_failure():
    w = mps_split.AbortWatch([sys.executable, "-c", "print('log: Cannot run while sandboxed')"])
    assert not w.start()
    assert "sandboxed" in w.why
    assert w.since(0, grace=0) is None


@pytest.mark.parametrize("chip,env,want", [
    ("Apple M1 Pro", "", torch.float16),
    ("Apple M2 Max", "", torch.float16),
    ("Apple M3", "", torch.bfloat16),
    ("Apple M5 Max", "", torch.bfloat16),
    ("", "", torch.bfloat16),
    ("Apple M2 Max", "bf16", torch.bfloat16),
    ("Apple M5 Max", "FP32", torch.float32),
    ("Apple M5 Max", "fp16", torch.float16),
    ("Apple M2 Max", "nonsense", torch.float16),
])
def test_vae_dtype(monkeypatch, chip, env, want):
    monkeypatch.setattr(mps_split, "_chip", lambda: chip)
    monkeypatch.setenv("KUKKIRI_LTX_VAE_DTYPE", env)
    dtype, why = mps_split.vae_dtype()
    assert dtype == want
    assert bool(why) == (want != torch.bfloat16 or env.lower() == "bf16")


@pytest.mark.parametrize("chip,env,want", [
    ("Apple M1", "", "fp16"),
    ("Apple M2 Max", "", "fp16"),
    ("Apple M3 Pro", "", "dense"),
    ("Apple M5 Max", "", "dense"),
    ("", "", "dense"),
    ("Apple M2 Max", "dense", "dense"),
    ("Apple M5 Max", "FP16", "fp16"),
    ("Apple M2 Max", "PACK", "pack"),
    ("Apple M2 Max", "nonsense", "fp16"),
])
def test_int8_mode(monkeypatch, chip, env, want):
    monkeypatch.setattr(mps_split, "_chip", lambda: chip)
    monkeypatch.setenv("KUKKIRI_MPS_INT8", env)
    mode, why = mps_split.int8_mode()
    assert mode == want
    assert bool(why) == (want != "dense" or env.lower() == "dense")


def test_pack_is_not_dense():
    lin = Int8Linear(8, 8)
    assert mps_split._dense(lin)
    lin.MPS_MODE = "fp16"
    assert mps_split._dense(lin)
    lin.MPS_MODE = "pack"
    assert not mps_split._dense(lin)
