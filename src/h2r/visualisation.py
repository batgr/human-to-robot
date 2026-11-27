"""What a model computes inside: attention weights and MLP activations, read with hooks on any module (the world model's
encoder, IDM, predictor, projector, or a standalone ViT), in eval mode, without changing the model"""

from contextlib import contextmanager

import torch
from einops import rearrange
from torch import nn

from h2r.models.module import Attention, CrossAttention


@contextmanager
def _inspecting(module):
    """Eval mode and no gradient during the forward pass, every module's mode restored afterwards"""
    modes = [(m, m.training) for m in module.modules()]
    module.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for m, mode in modes:
            m.training = mode


def _encoder_kwargs(module):
    """Hugging Face encoders (.model) take any image size, as in JEPA.encode"""
    return {"interpolate_pos_encoding": True} if hasattr(module, "model") else {}


def _weights(q, k, heads, causal):
    """softmax(q k^T / sqrt(d)) per head: (inputs, heads, queries, keys), as scaled_dot_product_attention"""
    q, k = (rearrange(t.float(), "b t (h d) -> b h t d", h=heads) for t in (q, k))
    scores = q @ k.transpose(-2, -1) / q.size(-1) ** 0.5
    if causal:
        future = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    return scores.softmax(-1)


def attention_maps(module, *inputs):
    """Attention weights of every attention layer of module, in the order they run, for inputs given as to its forward.
    - ViT / DINOv2 encoder (Hugging Face, has .model): inputs = pixels (N, 3, H, W) in [0, 255] -> (layers, N, heads, 1 +
      patches, 1 + patches), token 0 = CLS;
    - our modules (Attention, CrossAttention): the weights are recomputed from the projections the layer used, with the
      causal flag of that call -> (layers, inputs, heads, queries, keys). IDM: one input per pair (s_t, s_t+1) of the
      clips; its self-attention between s_t and s_t+1 (2 x 2) if it has one, then the readout of its query over the
      pair (1 x 2, always last);
    a list instead of a stacked tensor when the layers have different shapes (IDM with self-attention).
    """
    if hasattr(module, "model"):  # Hugging Face returns the weights itself, with the eager implementation only
        previous = module.model.config._attn_implementation
        module.model.set_attn_implementation("eager")
        try:
            with _inspecting(module):
                out = module(inputs[0].float(), output_attentions=True, **_encoder_kwargs(module))
        finally:
            module.model.set_attn_implementation(previous)
        return torch.stack(out.attentions).cpu()

    maps, projections = [], {}  # the projections each layer computes just before its own hook runs

    def keep(name):
        return lambda _m, _args, output: projections.__setitem__(name, output)

    def self_attention(attn, args, kwargs, _output):
        q, k, _ = projections["qkv"].chunk(3, dim=-1)
        causal = kwargs.get("causal", args[1] if len(args) > 1 else True)  # the flag this call used
        maps.append(_weights(q, k, attn.heads, causal).cpu())

    def cross_attention(attn, _args, _kwargs, _output):
        k, _ = projections["kv"].chunk(2, dim=-1)
        maps.append(_weights(projections["q"], k, attn.heads, causal=False).cpu())

    hooks = []
    for m in module.modules():
        if isinstance(m, Attention):
            hooks += [m.to_qkv.register_forward_hook(keep("qkv")),
                      m.register_forward_hook(self_attention, with_kwargs=True)]
        elif isinstance(m, CrossAttention):
            hooks += [m.to_q.register_forward_hook(keep("q")), m.to_kv.register_forward_hook(keep("kv")),
                      m.register_forward_hook(cross_attention, with_kwargs=True)]
    try:
        with _inspecting(module):
            module(*inputs)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(maps) if len({m.shape for m in maps}) == 1 else maps


def cls_attention_stats(att):
    """Statistics of the CLS token's attention over the images of att (layers, images, heads, queries, tokens), CLS
    query = token 0, on all its tokens (CLS itself included), each (layers, heads):
    - std, max, min: attention weights over the tokens of one image, averaged over the images; the mean is always
      1 / tokens; uniform attention: std 0, max = min = 1 / tokens;
    - content: share of the variance of the weights due to the image, law of total variance over (images, tokens):
      Var = Var_tokens(mean over images) [position] + mean_tokens(Var over images) [content]; 0 = the head looks at
      the same tokens whatever the image, 1 = where it looks depends only on the image;
    - tokens: their number"""
    w = att[:, :, :, 0].float()  # (layers, images, heads, tokens)
    content = w.var(1, unbiased=False).mean(-1) / w.transpose(1, 2).flatten(2).var(-1, unbiased=False)
    return {"std": w.std(-1, unbiased=False).mean(1), "max": w.amax(-1).mean(1), "min": w.amin(-1).mean(1),
            "content": content, "tokens": w.shape[-1]}


def mlp_activations(module, *inputs):
    """Output of every GELU of module (torch and Hugging Face), in the order they run: (layers, inputs, ..., units).
    Encoder: (layers, N, 1 + patches, units); IDM and predictor: (layers, clips, transitions or 1, units); projector and
    pred_proj: (1, rows, units)"""
    outputs = []
    hooks = [m.register_forward_hook(lambda _m, _args, output: outputs.append(output.float().cpu()))
             for m in module.modules() if isinstance(m, nn.GELU) or type(m).__name__ == "GELUActivation"]
    try:
        with _inspecting(module):
            module(*(x.float() for x in inputs), **_encoder_kwargs(module))
    finally:
        for hook in hooks:
            hook.remove()
    return torch.stack(outputs)


# Figures. att: what attention_maps returns, act: what mlp_activations returns; layers and heads 0-based.


def show_images(batch, n=None):
    """The first n clips (all of them if None) of a batch (B, T, 3, H, W) uint8: one row per clip, its frames in
    order"""
    import matplotlib.pyplot as plt

    batch = batch[:n]
    b, t = batch.shape[:2]
    figure, axes = plt.subplots(b, t, figsize=(2 * t, 2 * b), squeeze=False, layout="constrained")
    for i in range(b):
        for j in range(t):
            axes[i, j].imshow(batch[i, j].permute(1, 2, 0).to(torch.uint8))  # (3, H, W) -> (H, W, 3)
            axes[i, j].axis("off")
            axes[i, j].set_title(f"clip {i}, t = {j}", fontsize=9)
    plt.show()


def _units(weights, tokens, relative):
    """Attention weights as shown: in % of the attention, or relative=True in units of the uniform weight 1 / tokens
    (weights x tokens: 1 = the token gets its share, 2 = twice its share, 0 = ignored)"""
    if relative:
        return weights * tokens, f"x uniform (1 = 1/{tokens})"
    return weights * 100, "% of the attention"


def show_attention_matrix(att, layers, image=0, title=None, labels=None, relative=False):
    """Full query x key matrices of the given layers, one panel per head, for one input; labels names the tokens (e.g.
    ["s_t", "s_t+1"]) and writes each weight in its cell; relative: see _units"""
    import matplotlib.pyplot as plt

    layers = [layers] if isinstance(layers, int) else list(layers)
    weights, unit = _units(att[layers, image].float(), att.shape[-1], relative)  # (layers, heads, tokens, tokens)
    vmax = weights.max().item() if relative else 100
    heads = weights.shape[1]
    figure, axes = plt.subplots(len(layers), heads, figsize=(4 * heads + 1, 4 * len(layers)), squeeze=False,
                                layout="constrained")
    for r, layer in enumerate(layers):
        for h in range(heads):
            shown = axes[r, h].imshow(weights[r, h], cmap="YlGnBu", vmin=0, vmax=vmax)
            axes[r, h].set(title=f"layer {layer}, head {h}", xlabel="key", ylabel="query")
            if labels:
                ticks = range(len(labels))
                axes[r, h].set(xticks=ticks, xticklabels=labels, yticks=ticks, yticklabels=labels)
                for q in ticks:
                    for k in ticks:
                        value = weights[r, h, q, k].item()
                        axes[r, h].text(k, q, f"{value:.2f}", ha="center", va="center",
                                        color="white" if value > 0.6 * vmax else "black")
    figure.colorbar(shown, ax=axes, label=unit)
    if title:
        figure.suptitle(title)
    plt.show()


def show_cls_attention(att, images, layers, image=0, vmax=None, title=None, relative=False):
    """Encoder: where the CLS token looks, its weights on the patches over the image, one panel per head; vmax = top of
    the color scale as an attention weight (0.01 = 1 %), None = the largest weight shown; relative: see _units"""
    import matplotlib.pyplot as plt

    layers = [layers] if isinstance(layers, int) else list(layers)
    tokens = att.shape[-1]
    heads, g = att.shape[2], int((tokens - 1) ** 0.5)
    raw = att[layers, image, :, 0, 1:].float().reshape(len(layers), heads, g, g)  # query = CLS (token 0), patch keys
    weights, unit = _units(raw, tokens, relative)
    vmax = weights.max().item() if vmax is None else _units(torch.tensor(vmax), tokens, relative)[0].item()
    picture = images[image].permute(1, 2, 0).to(torch.uint8).cpu()
    h, w = picture.shape[:2]
    figure, axes = plt.subplots(len(layers), heads + 1, figsize=(2.5 * (heads + 1) + 1, 2.5 * len(layers)),
                                squeeze=False, layout="constrained")
    for r, layer in enumerate(layers):
        axes[r, 0].imshow(picture)
        axes[r, 0].set_ylabel(f"layer {layer}")
        for head in range(heads):
            axes[r, head + 1].imshow(picture)
            shown = axes[r, head + 1].imshow(weights[r, head], cmap="YlGnBu", vmin=0, vmax=vmax, alpha=0.7,
                                             extent=(0, w, h, 0))
            axes[0, head + 1].set_title(f"head {head}", fontsize=9)
    for axis in axes.flat:
        axis.set(xticks=[], yticks=[])
    figure.colorbar(shown, ax=axes, label=unit)
    figure.suptitle("attention of the CLS token" + (f", {title}" if title else ""))
    plt.show()


def show_cls_weights(att, layer, image=0, sort=False, title=None, relative=False):
    """Encoder: the CLS token's attention weights on every token (CLS itself first, then the patches in raster order) of
    one layer, one panel per head; dashed line = uniform attention. sort=True orders the weights from largest to
    smallest: a flat curve on the line = diffuse attention, a steep drop = attention on a few patches; relative: see
    _units"""
    import matplotlib.pyplot as plt

    tokens = att.shape[-1]
    weights, unit = _units(att[layer, image, :, 0].float(), tokens, relative)  # (heads, tokens): row of the CLS query
    uniform = _units(torch.tensor(1 / tokens), tokens, relative)[0].item()
    heads = weights.shape[0]
    figure, axes = plt.subplots(1, heads, figsize=(4 * heads, 3), squeeze=False, sharey=True, layout="constrained")
    for h, axis in enumerate(axes[0]):
        w = weights[h].sort(descending=True).values if sort else weights[h]
        axis.plot(range(tokens), w, linewidth=1)
        if not sort:
            axis.plot(0, w[0], "o", color="C3", label=f"CLS itself {w[0]:.2f}")
            axis.legend(fontsize=8)
        axis.axhline(uniform, color="gray", linestyle="--", linewidth=1)
        axis.set(title=f"layer {layer}, head {h}", xlabel="rank" if sort else "token (0 = CLS)")
    axes[0, 0].set_ylabel(unit)
    figure.suptitle("CLS attention weights" + (", sorted" if sort else "") + (f", {title}" if title else ""))
    plt.show()


def show_cls_attention_stats(models, relative=False):
    """What cls_attention_stats returns for each model of models {name: stats}: one figure per model, one heatmap layer
    x head per statistic, values written in the cells, the same color scale for every model; relative: see _units"""
    import matplotlib.pyplot as plt

    shown = {}
    for title, stats in models.items():
        shown[title] = {k: _units(stats[k], stats["tokens"], relative)[0] for k in ("std", "max", "min")}
        shown[title]["content"] = stats["content"]
    unit = "x uniform" if relative else "%"
    names = {"std": f"std ({unit})", "max": f"max ({unit})", "min": f"min ({unit})", "content": "content share"}
    limits = {k: (0, max(st[k].max().item() for st in shown.values())) for k in ("std", "max", "min")}
    limits["content"] = (0, 1)
    for title, stats in shown.items():
        layers, heads = stats["std"].shape
        figure, axes = plt.subplots(1, len(names), figsize=(2.2 * heads * len(names) + 1, 0.45 * layers + 1.5),
                                    layout="constrained")
        for axis, (key, name) in zip(axes, names.items()):
            values, (low, high) = stats[key], limits[key]
            axis.imshow(values, cmap="YlGnBu", aspect="auto", vmin=low, vmax=high)
            for l in range(layers):
                for h in range(heads):
                    dark = (values[l, h] - low) / (high - low) > 0.6
                    axis.text(h, l, f"{values[l, h]:.2f}", ha="center", va="center", fontsize=8,
                              color="white" if dark else "black")
            axis.set(title=name, xlabel="head", ylabel="layer", xticks=range(heads), yticks=range(layers))
        figure.suptitle(f"CLS attention, mean over the images, {title}")
        plt.show()


def show_cls_attention_spread(att, layer, title=None, relative=False):
    """Encoder, one layer: mean and std over the images of the CLS token's weight on each patch, one column per head.
    Mean map = where the CLS looks whatever the image (position); std map = where it changes from one image to another
    (content); relative: see _units"""
    import matplotlib.pyplot as plt

    w, unit = _units(att[layer, :, :, 0, 1:].float(), att.shape[-1], relative)  # (images, heads, patches)
    heads, g = w.shape[1], int(w.shape[-1] ** 0.5)
    maps = {"mean": w.mean(0).reshape(heads, g, g), "std": w.std(0, unbiased=False).reshape(heads, g, g)}
    figure, axes = plt.subplots(2, heads, figsize=(3 * heads + 1, 6), squeeze=False, layout="constrained")
    for r, (name, values) in enumerate(maps.items()):
        for h in range(heads):
            shown = axes[r, h].imshow(values[h], cmap="YlGnBu", vmin=0, vmax=values.max().item())
            axes[r, h].set(title=f"{name}, head {h}", xticks=[], yticks=[])
        figure.colorbar(shown, ax=axes[r], label=f"{name} ({unit})")
    figure.suptitle(f"CLS attention over {w.shape[0]} images, layer {layer}" + (f", {title}" if title else ""))
    plt.show()


def show_activation_matrix(act, layers, image=0, vmax=None, rows="token", title=None):
    """MLP activations (what mlp_activations returns) of the given layers for one input: rows = its tokens (or clips,
    images), columns = the MLP units, color = GELU output; vmax None = the largest value of each layer"""
    import matplotlib.pyplot as plt

    layers = [layers] if isinstance(layers, int) else list(layers)
    values = act[layers, image]  # (layers, rows, units)
    figure, axes = plt.subplots(1, len(layers), figsize=(6 * len(layers) + 1, 5), squeeze=False, layout="constrained")
    for c, layer in enumerate(layers):
        top = values[c].max().item() if vmax is None else vmax
        shown = axes[0, c].imshow(values[c], cmap="YlGnBu", vmin=-0.17, vmax=top, aspect="auto",
                                  interpolation="nearest")  # GELU min = -0.17
        axes[0, c].set(title=f"layer {layer}", xlabel="MLP unit", ylabel=rows)
        figure.colorbar(shown, ax=axes[0, c], label="GELU output")
    if title:
        figure.suptitle(title)
    plt.show()


def show_patch_activation(act, images, layers, image=0, vmax=None, title=None):
    """Encoder: mean GELU output of each patch (over the MLP units, CLS left out) over the image, one panel per layer;
    vmax None = the largest value of each layer"""
    import matplotlib.pyplot as plt

    layers = [layers] if isinstance(layers, int) else list(layers)
    g = int((act.shape[2] - 1) ** 0.5)
    means = act[layers, image, 1:].mean(dim=-1).reshape(len(layers), g, g)
    picture = images[image].permute(1, 2, 0).to(torch.uint8).cpu()
    h, w = picture.shape[:2]
    figure, axes = plt.subplots(1, len(layers) + 1, figsize=(2.5 * (len(layers) + 1) + 1, 2.5), squeeze=False,
                                layout="constrained")
    axes[0, 0].imshow(picture)
    for c, layer in enumerate(layers):
        axes[0, c + 1].imshow(picture)
        shown = axes[0, c + 1].imshow(means[c], cmap="YlGnBu", alpha=0.7, extent=(0, w, h, 0), vmax=vmax)
        axes[0, c + 1].set_title(f"layer {layer}", fontsize=9)
        figure.colorbar(shown, ax=axes[0, c + 1], label="mean GELU output")
    for axis in axes.flat:
        axis.set(xticks=[], yticks=[])
    figure.suptitle("mean GELU output of each patch" + (f", {title}" if title else ""))
    plt.show()


def show_idm_attention(maps):
    """IDM readout: weight of its query on s_t+1 per head, mean ± std over the pairs, one bar per model of maps
    {name: att}; 0.5 = both states read equally"""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 3.5), layout="constrained")
    width = 0.8 / len(maps)
    for n, (name, att) in enumerate(maps.items()):
        share = att[-1][:, :, 0, 1]  # (pairs, heads): the readout is the IDM's last attention
        heads = torch.arange(share.shape[1])
        axis.bar(heads + n * width, share.mean(0), width, yerr=share.std(0), capsize=3, label=name,
                 color=plt.cm.viridis(n / max(len(maps) - 1, 1)))
    axis.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axis.set(xticks=heads + width * (len(maps) - 1) / 2, xticklabels=[f"head {h}" for h in heads.tolist()], ylim=(0, 1),
             ylabel="attention on s_t+1 (mean ± std over pairs)")
    axis.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()
