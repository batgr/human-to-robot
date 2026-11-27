import pytest
import torch
from einops import rearrange

from h2r.models.jepa import build_model
from h2r.visualisation import attention_maps, cls_attention_stats, mlp_activations


@pytest.fixture
def world_model():
    torch.manual_seed(0)
    cfg = {
        "encoder": {"type": "vit", "image_size": 16, "patch_size": 4, "dim": 12, "depth": 2, "heads": 3},
        "projector": {"hidden_dim": 20, "output_dim": 12},
        "predictor": {"dim": 12, "num_frames": 4, "depth": 2, "heads": 3, "dim_head": 4, "mlp_ratio": 2},
        "pred_proj": {"input_dim": 12, "hidden_dim": 18, "output_dim": 12},
        "idm": {"dim": 12, "heads": 3, "mlp_ratio": 2},
    }
    model = build_model(cfg).eval()
    torch.nn.init.normal_(model.idm.head.weight, std=0.05)
    return model


@pytest.fixture
def clip():
    """2 clips of 3 frames, 16 x 20 px: a 4 x 5 patch grid"""
    return torch.randint(0, 256, (2, 3, 3, 16, 20), generator=torch.Generator().manual_seed(9)).float()


def test_encoder_attention_is_the_vit_attention(world_model, clip):
    """The weights of every layer match softmax(q k^T * scaling) of the ViT's own projections; the attention
    implementation and the training mode are restored"""
    encoder, images = world_model.encoder, clip.flatten(0, 1)
    encoder.train()
    before = encoder.model.config._attn_implementation
    att = attention_maps(encoder, images)
    assert att.shape == (2, 6, 3, 21, 21)  # (layers, images, heads, CLS + 20 patches, same)
    assert encoder.model.config._attn_implementation == before and encoder.training

    layer = encoder.model.layers[0].attention
    seen = {}
    hooks = [layer.q_proj.register_forward_hook(lambda m, a, o: seen.__setitem__("q", o)),
             layer.k_proj.register_forward_hook(lambda m, a, o: seen.__setitem__("k", o))]
    with torch.no_grad():
        encoder.eval()(images, interpolate_pos_encoding=True)
    for hook in hooks:
        hook.remove()
    q, k = (rearrange(seen[n], "b t (h d) -> b h t d", h=3) for n in ("q", "k"))
    torch.testing.assert_close(att[0], (q @ k.transpose(-2, -1) * layer.scaling).softmax(-1))


def test_predictor_attention_is_causal(world_model, clip):
    emb = world_model.encode(clip)
    z, _ = world_model.idm(emb)
    att = attention_maps(world_model.predictor, emb[:, :-1], z)
    assert att.shape == (2, 2, 3, 2, 2)  # (layers, clips, heads, states, states)
    assert torch.count_nonzero(att.triu(diagonal=1)) == 0
    torch.testing.assert_close(att.sum(-1), torch.ones(2, 2, 3, 2))


def test_idm_self_attention_is_not_masked_and_readout_comes_last(world_model, clip):
    """IDM with self-attention: a list [self-attention (2 x 2, both states see each other), readout (1 x 2)]"""
    emb = world_model.encode(clip)
    self_att, readout = attention_maps(world_model.idm, emb)
    assert self_att.shape == (4, 3, 2, 2) and readout.shape == (4, 3, 1, 2)  # (pairs of the 2 clips, heads, ...)
    seen = {}
    attn = world_model.idm.readout.attn
    hook = attn.register_forward_hook(lambda m, a, kw, o: seen.__setitem__("x", a[0]), with_kwargs=True)
    with torch.no_grad():
        world_model.idm(emb)
    hook.remove()
    q, k, _ = attn.to_qkv(seen["x"]).chunk(3, dim=-1)
    q, k = (rearrange(t, "b t (h d) -> b h t d", h=3) for t in (q, k))
    expected = (q @ k.transpose(-2, -1) / q.size(-1) ** 0.5).softmax(-1)  # no causal mask
    torch.testing.assert_close(self_att, expected.detach())
    assert (self_att[..., 0, 1] > 0).all()  # s_t sees s_t+1
    torch.testing.assert_close(readout.sum(-1), torch.ones(4, 3, 1))


def test_mlp_activations_per_module(world_model, clip):
    emb = world_model.encode(clip)
    z, _ = world_model.idm(emb)
    assert mlp_activations(world_model.encoder, clip.flatten(0, 1)).shape == (2, 6, 21, 48)  # mlp_ratio 4 * 12
    assert mlp_activations(world_model.predictor, emb[:, :-1], z).shape == (2, 2, 2, 24)
    assert mlp_activations(world_model.idm, emb).shape == (1, 4, 1, 24)  # one readout MLP, 2 pairs x 2 clips
    assert mlp_activations(world_model.projector, torch.randn(6, 12)).shape == (1, 6, 20)


def test_hooks_are_removed_after_a_failure(world_model, clip):
    with pytest.raises(Exception):
        attention_maps(world_model.predictor, torch.randn(2, 9, 5))  # wrong width
    with pytest.raises(Exception):
        mlp_activations(world_model.predictor, torch.randn(2, 9, 5))
    assert not any(m._forward_hooks for m in world_model.modules())
    attention_maps(world_model.idm, world_model.encode(clip))
    assert not any(m._forward_hooks for m in world_model.modules())


def test_cls_attention_stats():
    """Uniform: std 0, max = min = 1 / tokens; same weights on every image: content 0; position-free weights: content 1"""
    uniform = torch.full((1, 4, 1, 1, 5), 0.2)
    stats = cls_attention_stats(uniform)
    assert stats["tokens"] == 5
    torch.testing.assert_close(stats["std"], torch.zeros(1, 1))
    torch.testing.assert_close(stats["max"], torch.full((1, 1), 0.2))
    torch.testing.assert_close(stats["min"], torch.full((1, 1), 0.2))

    row = torch.tensor([0.4, 0.3, 0.1, 0.1, 0.1])
    same = row.expand(4, 5).reshape(1, 4, 1, 1, 5)
    assert cls_attention_stats(same)["content"].item() == pytest.approx(0)
    assert cls_attention_stats(same)["max"].item() == pytest.approx(0.4)

    rolled = torch.stack([row.roll(i) for i in range(5)]).reshape(1, 5, 1, 1, 5)  # every token gets each weight once
    assert cls_attention_stats(rolled)["content"].item() == pytest.approx(1)
