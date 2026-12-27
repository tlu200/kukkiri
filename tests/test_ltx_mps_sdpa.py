import pytest
import torch

attention = pytest.importorskip("ltx_core.model.transformer.attention")

from kukkiri.ltx import _mps_sdpa_off


def fake_sdpa(q, k, v, attn_mask=None):
    raise AssertionError("mps-sdpa must not be used")


@pytest.fixture
def installed(monkeypatch):
    monkeypatch.setattr(attention, "_mps_sdpa_opt", fake_sdpa)
    monkeypatch.setattr(attention, "_on_macos", lambda: True)
    monkeypatch.delenv("KUKKIRI_MPS_SDPA", raising=False)
    attention.automatic_attention.cache_clear()
    attention.automatic_masked_attention.cache_clear()
    yield
    attention.automatic_attention.cache_clear()
    attention.automatic_masked_attention.cache_clear()


def test_mps_uses_torch_sdpa_even_with_mps_sdpa_installed(installed):
    assert isinstance(attention.automatic_attention(), attention.MPSSdpaAttention)
    assert _mps_sdpa_off(torch.device("mps"))
    assert attention._mps_sdpa_opt is None
    for pick in (attention.automatic_attention(), attention.automatic_masked_attention()):
        assert isinstance(pick, attention.PytorchAttention)
    assert not _mps_sdpa_off(torch.device("mps"))


def test_env_keeps_mps_sdpa(installed, monkeypatch):
    monkeypatch.setenv("KUKKIRI_MPS_SDPA", "1")
    assert not _mps_sdpa_off(torch.device("mps"))
    assert attention._mps_sdpa_opt is fake_sdpa
    assert isinstance(attention.automatic_attention(), attention.MPSSdpaAttention)


@pytest.mark.parametrize("dev", ["cuda", "cpu"])
def test_other_devices_are_untouched(installed, dev):
    assert not _mps_sdpa_off(torch.device(dev))
    assert attention._mps_sdpa_opt is fake_sdpa
