import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import load_file, save_file  # noqa: E402

from qdmask import merge  # noqa: E402
from qdmask.batching import length_batches, pad_right  # noqa: E402
from qdmask.losses import objective, response_logprobs, response_positions  # noqa: E402


def test_response_positions_match_naive():
    P, R = [3, 5, 2], [4, 1, 3]
    b, t = response_positions(P, R, "cpu")
    naive = [(i, p + j) for i, (p, r) in enumerate(zip(P, R)) for j in range(r)]
    assert list(zip(b.tolist(), t.tolist())) == naive


def test_response_logprobs_and_objective():
    torch.manual_seed(0)
    V, H = 11, 4
    W = torch.randn(V, H)
    ids, attn = pad_right([[1, 2, 3, 4, 5], [6, 7, 8]], 0, "cpu")
    hidden = torch.randn(2, ids.shape[1], H, requires_grad=True)
    b, t = response_positions([2, 1], [3, 2], "cpu")
    lp, ent = response_logprobs(hidden, ids, b, t, W, with_entropy=True, chunk=2)
    ref = torch.log_softmax(hidden[b, t - 1] @ W.T, -1).gather(-1, ids[b, t][:, None]).squeeze(-1)
    assert torch.allclose(lp, ref, atol=1e-6)
    assert ent.shape == lp.shape and (ent > 0).all()
    w = torch.tensor([1.0, 0, 1, 1, 0])
    ce = objective(lp, w, "ce", 3.0)
    assert torch.allclose(ce, -(lp * w).sum() / 3)
    dft = objective(lp, torch.ones(5), "dft", 5.0)
    assert torch.allclose(dft, (-(lp) * lp.exp()).sum() / 5)

    def grad_of(loss_fn):
        h = hidden.detach().clone().requires_grad_(True)
        lp_, _ = response_logprobs(h, ids, b, t, W, with_entropy=False)
        loss_fn(lp_).backward()
        return h.grad

    g_dft = grad_of(lambda x: objective(x, torch.ones(5), "dft", 5.0))
    g_sg = grad_of(lambda x: (-(x) * x.exp().detach()).sum() / 5)   # sg(p): p acts only as a weight
    g_full = grad_of(lambda x: (-(x) * x.exp()).sum() / 5)          # gradient not stopped
    assert torch.allclose(g_dft, g_sg, atol=1e-6)
    assert not torch.allclose(g_dft, g_full, atol=1e-4)


def test_length_batches():
    lens = [5, 100, 7, 60, 60, 3]
    bs = length_batches(lens, 130)
    assert sorted(i for b in bs for i in b) == list(range(6))
    for b in bs:
        assert max(lens[i] for i in b) * len(b) <= 130 or len(b) == 1


def _fake_checkpoint(tmp_path, vl_prefix=True):
    base = tmp_path / "base"
    base.mkdir()
    pre = "model.language_model." if vl_prefix else "model."
    sd = {
        pre + "layers.0.mlp.down_proj.weight": torch.randn(6, 8).to(torch.bfloat16),
        pre + "layers.0.self_attn.q_proj.weight": torch.randn(8, 6).to(torch.bfloat16),
        pre + "embed_tokens.weight": torch.randn(10, 6).to(torch.bfloat16),
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(3, 3).to(torch.bfloat16),
        "mtp.fc.weight": torch.randn(3, 3).to(torch.bfloat16),
    }
    shard = "model.safetensors-00001-of-00001.safetensors"
    save_file(sd, str(base / shard), metadata={"format": "pt"})
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: shard for k in sd}}))
    (base / "config.json").write_text("{}")
    return base, sd, shard, pre


def _fake_adapter(tmp_path, r=2, alpha=4):
    ad = tmp_path / "adapter"
    ad.mkdir()
    A1, B1 = torch.randn(r, 8), torch.randn(6, r)
    A2, B2 = torch.randn(r, 6), torch.randn(8, r)
    save_file({
        "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": A1,
        "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": B1,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A2,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B2,
    }, str(ad / "adapter_model.safetensors"))
    (ad / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": alpha}))
    return ad, (A1, B1, A2, B2), alpha / r


@pytest.mark.parametrize("vl_prefix", [True, False])
def test_merge_into_checkpoint(tmp_path, vl_prefix):
    base, sd, shard, pre = _fake_checkpoint(tmp_path, vl_prefix)
    ad, (A1, B1, A2, B2), scale = _fake_adapter(tmp_path)
    out = tmp_path / "merged"
    info = merge.merge(base, ad, out)
    assert info["merged_modules"] == 2
    m = load_file(str(out / shard))
    assert set(m) == set(sd)
    exp = (sd[pre + "layers.0.mlp.down_proj.weight"].float() + scale * B1 @ A1).to(torch.bfloat16)
    assert torch.equal(m[pre + "layers.0.mlp.down_proj.weight"], exp)
    exp2 = (sd[pre + "layers.0.self_attn.q_proj.weight"].float() + scale * B2 @ A2).to(torch.bfloat16)
    assert torch.equal(m[pre + "layers.0.self_attn.q_proj.weight"], exp2)
    for k in ("model.visual.blocks.0.attn.qkv.weight", "mtp.fc.weight", pre + "embed_tokens.weight"):
        assert torch.equal(m[k], sd[k])
    assert (out / "config.json").exists() and (out / "model.safetensors.index.json").exists()


def test_merge_rejects_unknown_module(tmp_path):
    base, *_ = _fake_checkpoint(tmp_path)
    ad = tmp_path / "adapter"
    ad.mkdir()
    save_file({"base_model.model.model.layers.9.mlp.up_proj.lora_A.weight": torch.randn(2, 8),
               "base_model.model.model.layers.9.mlp.up_proj.lora_B.weight": torch.randn(6, 2)},
              str(ad / "adapter_model.safetensors"))
    (ad / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}))
    with pytest.raises(KeyError):
        merge.merge(base, ad, tmp_path / "out")
