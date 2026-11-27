import re

import torch
import torch.nn.functional as F
from einops import rearrange
from torch.utils.data import DataLoader
from h2r.data.artifacts import active_root, provenance
from h2r.data.dataset import ClipDataset, shards
from h2r.metrics.latent_actions import LatentActions
from h2r.metrics.prediction import PredictionQuality, PredictorInternals, RolloutError
from h2r.metrics.representation import RepresentationHealth
from h2r.training.utils import (
    EpochSampler,
    build_optimizer,
    flops,
    forever,
    log,
    open_run,
    optimizer_step,
    progress,
    resume,
    rng_state,
    save_checkpoint,
    save_last,
    set_rng_state,
    setup,
    trainable_state,
    update_ratios,
)
import time
from pathlib import Path
import pyarrow.parquet as pq
import yaml
from h2r.models.jepa import build_model
from h2r.models.module import SIGReg


def build_loaders(cfg, device, root=None):
    clip_len = cfg["clip_len"]
    root = active_root(root or cfg["data"]["processed_dir"])
    ds_train = ClipDataset(root, "train", clip_len, cfg["stride"])  # val: every start, comparable runs
    if len(ds_train) < cfg["batch_size"]:
        raise ValueError(f"{len(ds_train)} training clips in {root}: need a full batch of {cfg['batch_size']}")
    args = dict(
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=cfg["num_workers"] > 0,
    )
    train = DataLoader(ds_train, sampler=EpochSampler(len(ds_train), cfg["batch_size"], cfg["seed"]), drop_last=True, **args)
    val = train_eval = None
    val_root = validation_root(cfg, root)
    if shards(val_root, "val"):
        ds_val = ClipDataset(val_root, "val", clip_len)
        if not len(ds_val):
            raise ValueError(f"no validation clips of {clip_len} frames in {val_root}")
        order = torch.randperm(
            len(ds_val), generator=torch.Generator().manual_seed(0)
        ).tolist()
        val = DataLoader(ds_val, sampler=order, drop_last=False, **args)
        # as many training clips as validation clips, always the same: the loss terms in eval mode on both sides
        subset = torch.randperm(len(ds_train), generator=torch.Generator().manual_seed(0))[: len(ds_val)].tolist()
        train_eval = DataLoader(ds_train, sampler=subset, drop_last=False, **args)
    return train, val, train_eval


def validation_root(cfg, root):
    """The dataset whose val split validates the run: data.val_dir (the same for several runs, e.g. on nested data
    sizes) or the training dataset. Its validation videos must not be training videos"""
    val_dir = cfg["data"].get("val_dir")
    if not val_dir:
        return root
    val_root = active_root(val_dir)
    videos = lambda r, split: {v for path in shards(r, split) for v in pq.read_table(path, columns=["video"])["video"].to_pylist()}
    shared = videos(val_root, "val") & videos(root, "train")
    if shared:
        raise ValueError(f"{len(shared)} validation videos of {val_root} are training videos of {root}")
    return val_root


def train(cfg):
    if cfg["resume"]:
        run_dir = Path(cfg["resume"])
        cfg = yaml.safe_load(open(run_dir / "config.yaml"))  
        cfg["resume"] = str(run_dir)
    device, autocast = setup(cfg)
    torch.set_float32_matmul_precision("high")

    root = active_root(cfg["data"]["processed_dir"])
    dataset = provenance(root)
    if cfg["resume"] and "dataset" in cfg and cfg["dataset"]["id"] != dataset["id"]:
        raise ValueError("the dataset changed since this run was saved")
    cfg = cfg | {"dataset": dataset}
    if cfg["data"].get("val_dir"):
        val_dataset = provenance(cfg["data"]["val_dir"])
        if cfg["resume"] and "val_dataset" in cfg and cfg["val_dataset"]["id"] != val_dataset["id"]:
            raise ValueError("the validation dataset changed since this run was saved")
        cfg = cfg | {"val_dataset": val_dataset}
    train_loader, val_loader, train_eval_loader = build_loaders(cfg, device, root)
    train_clips = next(iter(train_loader))  # fixed training batch (the first of epoch 0), for gradient_shares

    # one learned position per state the predictor reads: the clip_len - 1 states of a clip, set here so they never disagree
    predictor = cfg["model"]["predictor"] | {"num_frames": cfg["clip_len"] - 1}
    cfg = cfg | {"model": cfg["model"] | {"predictor": predictor}}
    model = build_model(cfg["model"]).to(device)
    sigreg = SIGReg().to(device)
    opt, sched = build_optimizer(model, cfg["optim"], cfg["iterations"])

    best_metric = cfg.get("best_metric", "val/total")
    start, best = 1, float("inf")
    clip = train_clips[:1].to("meta")
    forward = flops(model, lambda m: m.predict((emb := m.encode(clip))[:, :-1], m.idm(emb)[0]))
    step_flops = flops(model, lambda m: losses(m, SIGReg().to("meta"), m.encode(clip), cfg)["loss"].backward())
    total = step_flops * cfg["batch_size"] * cfg["iterations"]  # rollout terms counted from the first step
    cfg = cfg | {"compute": {"forward_gflops_per_clip": forward / 1e9, "step_gflops_per_clip": step_flops / 1e9,
                             "total_flops": float(total)}}
    run_dir, wandb_run = open_run(cfg, cfg["resume"])
    if cfg["resume"]:  # last, so that nothing above draws from the restored generators
        start, best = resume(run_dir, model, opt, sched, device)
    elif cfg.get("save_every"):  # the initial weights, step 0 of the run's own curves
        save_checkpoint(run_dir / "step-0.pt", model=trainable_state(model), step=0)
    train_iter = forever(train_loader, start)  # the batches a run that never stopped would see from this step
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"run: {run_dir} | device: {device} | trainable params: {n_params}")
    print(f"per clip: {forward / 1e9:.1f} GFLOPs forward, {step_flops / 1e9:.1f} per training step | run: {total:.2e} FLOPs")

    model.train()
    sums, data_time, t0 = {}, 0.0, time.time()
    teacher_forcing = {**cfg, "loss": {**cfg["loss"], "rollout_steps": 1}}
    epoch_steps = train_loader.sampler.n // cfg["batch_size"]  # whole batches per epoch (the sampler skips some on resume)
    rollout_from = cfg["loss"]["rollout_from"]  # first step of the k-step loss
    

    for step in range(start, cfg["iterations"] + 1):
        step_cfg = cfg if step >= rollout_from else teacher_forcing

        t = time.time()
        clip = next(train_iter).to(device, non_blocking=True)
        data_time += time.time() - t

        logging = step % cfg["log_every"] == 0
        if logging:  
            before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.ndim == 2}
        out = train_step(model, sigreg, clip, opt, sched, step_cfg, autocast)
        for k, v in out.items():
            sums[k] = sums.get(k, 0) + v.detach()

        if logging:
            n = cfg["log_every"]
            metrics = train_metrics(sums, n, cfg, model, before) | progress(
                sched, n, time.time() - t0, cfg["batch_size"], data_time, device
            ) | {"system/epoch": (step - 1) // epoch_steps}
            log(run_dir, step, metrics, wandb_run)
            sums, data_time, t0 = {}, 0.0, time.time()

        if step % cfg["eval_every"] == 0 or step == cfg["iterations"]:
            t_eval = time.time()
            training_rng = rng_state()  # validation draws must not change the training's: same run, evaluated or not
            if val_loader is not None:
                metrics = evaluate(model, sigreg, val_loader, step_cfg, device, autocast)
                metrics |= evaluate_losses(model, sigreg, train_eval_loader, step_cfg, device, autocast, "train_eval")
                metrics |= gradient_shares(model, sigreg, train_clips.to(device), step_cfg, autocast)
                metrics["system/eval_s"] = time.time() - t_eval
                log(run_dir, step, metrics, wandb_run)
                if metrics[best_metric] < best:
                    best = metrics[best_metric]
                    save_checkpoint(run_dir / "best.pt", model=trainable_state(model), step=step, **{best_metric: best})
            set_rng_state(training_rng)
            save_last(run_dir, model, opt, sched, step, best)
            t0 += time.time() - t_eval
        if cfg.get("save_every") and step % cfg["save_every"] == 0:  # to probe the run over training, evaluated or not
            save_checkpoint(run_dir / f"step-{step}.pt", model=trainable_state(model), step=step)

    if wandb_run is not None:
        wandb_run.finish()


def train_metrics(sums, n, cfg, model, before):
    """The outputs of train_step summed over the last n steps -> the logged training metrics: loss terms (and their
    weighted share of the loss), gradient norms, share of clipped steps, update ratios (before: the weights before
    the last step)"""
    m = {k: v.item() / n for k, v in sums.items()}
    return {
        "loss/total": m["loss"],
        "loss/tf": m["tf"],
        "loss/kl": m["kl"],
        "loss/sigreg": m["sigreg"],
        "loss/kl_weighted": cfg["loss"]["beta"] * m["kl"],  # weighted terms: their real share of the loss
        "loss/sigreg_weighted": cfg["loss"]["sigreg"] * m["sigreg"],
        **{f"loss/{k}": v for k, v in m.items() if k.startswith("rollout")},
        **{f"optim/{k}": v for k, v in m.items() if k.startswith("gnorm")},
        "optim/clipped": m["clipped"],  # share of the steps whose gradient was clipped
        **{f"optim/{k}": v for k, v in update_ratios(model, before).items()},
    }


@torch.no_grad()
def evaluate(model, sigreg, loader, cfg, device, autocast):
    """Validation metrics"""
    model.eval()
    representation, prediction, internals, rollout, latent = (
        RepresentationHealth(),
        PredictionQuality(),
        PredictorInternals(),
        RolloutError(cfg["loss"]["rollout_context"]),
        LatentActions(),
    )
    terms, n = {}, 0
    for clip in loader:
        clip = clip.to(device, non_blocking=True)
        with autocast:
            emb = model.encode(clip)
            out = losses(model, sigreg, emb, cfg)
            z, _ = model.idm(emb)  # eval: z = mu
            pred = model.predict(emb[:, :-1], z)
            representation.update(emb, out["sigreg"])
            prediction.update(emb, pred, clip)
            internals.update(model, emb, z)
            rollout.update(model, emb, z)
            latent.update(model, emb, z, pred, out["kl"])
        add_terms(terms, out, len(clip))
        n += len(clip)
    model.train()
    groups = {
        "representation": representation,
        "prediction": prediction,
        "predictor": internals,
        "rollout": rollout,
        "latent_action": latent,
    }
    metrics = loss_metrics(terms, n, "val")
    for name, group in groups.items():
        metrics |= {f"{name}/{k}": v for k, v in group.compute().items()}
    return metrics


def layer_of(name):
    """Encoder or projector parameter -> its layer: embeddings, block_1..block_L, final_norm, projector"""
    if name.startswith("projector"):
        return "projector"
    block = re.search(r"\.layers?\.(\d+)\.", name)  # transformers 5: model.layers.i, 4: model.encoder.layer.i
    if block:
        return f"block_{int(block.group(1)) + 1}"
    return "embeddings" if "embeddings" in name else "final_norm"


def gradient_shares(model, sigreg, clip, cfg, autocast):
    """Which loss term moves the encoder and the projector, on one training batch (where.ipynb part 5: SIGReg gave 92 %
    of the encoder's gradient on the long CLS run, 100 % on patch16, tf opposed to it):
    - share_tf_<layer>: <g_pred, g> / |g|^2, g_pred the gradient of the prediction terms (tf and the rollout terms),
      g that of the whole loss; the shares of prediction, SIGReg and KL sum to 1, so SIGReg's is about 1 - this;
    - cos_tf_sigreg: cosine of the two gradients over the whole encoder (< 0: they pull against each other);
    - norm_tf, norm_sigreg: their norms over the whole encoder (weighted terms, before clipping).
    Adam rescales each parameter: the norms are not the update sizes, the shares give its direction."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad and n.startswith(("encoder", "projector"))]
    buffers = {n: b.clone() for n, b in model.named_buffers()}  # this train-mode pass must not move BatchNorm's statistics
    with autocast:
        out = losses(model, sigreg, model.encode(clip), cfg)
    terms = {
        "tf": out["tf"] + sum(v for k, v in out.items() if k.startswith("rollout")),
        "sigreg": cfg["loss"]["sigreg"] * out["sigreg"],
        "kl": cfg["loss"]["beta"] * out["kl"],
    }
    grads = {}
    for i, (k, term) in enumerate(terms.items()):
        g = torch.autograd.grad(term, [p for _, p in named], retain_graph=i < len(terms) - 1, allow_unused=True)
        grads[k] = [torch.zeros_like(p).flatten() if gi is None else gi.flatten() for gi, (_, p) in zip(g, named)]
    layers = {}
    for i, (n, _) in enumerate(named):
        layers.setdefault(layer_of(n), []).append(i)
    if any(n.startswith("encoder") for n, _ in named):
        layers["encoder"] = [i for i, (n, _) in enumerate(named) if n.startswith("encoder")]
    metrics = {}
    for layer, idx in layers.items():
        g = {k: torch.cat([v[i] for i in idx]).float() for k, v in grads.items()}
        total = sum(g.values())
        metrics[f"grads/share_tf_{layer}"] = float(g["tf"] @ total / total.square().sum().clamp_min(1e-30))
    if "encoder" in layers:
        g = {k: torch.cat([v[i] for i in layers["encoder"]]).float() for k, v in grads.items()}
        metrics["grads/cos_tf_sigreg"] = float(F.cosine_similarity(g["tf"], g["sigreg"], dim=0))
        metrics["grads/norm_tf"], metrics["grads/norm_sigreg"] = float(g["tf"].norm()), float(g["sigreg"].norm())
    with torch.no_grad():
        for n, b in model.named_buffers():
            b.copy_(buffers[n])
    return metrics


def add_terms(sums, out, n):
    """Accumulate the loss terms of a batch of n clips (outputs of losses)"""
    for k, v in out.items():
        sums[k] = sums.get(k, 0.0) + v.item() * n


def loss_metrics(sums, n, prefix):
    """Mean loss terms -> {prefix/total, prefix/tf, prefix/kl, prefix/sigreg, prefix/rollout_k}, unweighted"""
    return {f"{prefix}/{'total' if k == 'loss' else k}": v / n for k, v in sums.items()}


@torch.no_grad()
def evaluate_losses(model, sigreg, loader, cfg, device, autocast, prefix):
    """The training loss terms in eval mode (z = mu, BatchNorm running statistics), as on validation: on a fixed subset of
    training clips, the train side of the train / validation gap"""
    model.eval()
    sums, n = {}, 0
    for clip in loader:
        clip = clip.to(device, non_blocking=True)
        with autocast:
            add_terms(sums, losses(model, sigreg, model.encode(clip), cfg), len(clip))
        n += len(clip)
    model.train()
    return loss_metrics(sums, n, prefix)


def train_step(model, sigreg, clip, opt, sched, cfg, autocast):
    """One optimizer step on a batch of clips -> the loss terms and the gradient norms (optimizer_step)"""
    with autocast:
        out = losses(model, sigreg, model.encode(clip), cfg)
    return out | optimizer_step(out["loss"], model, opt, sched, cfg["optim"]["grad_clip"])


def losses(model, sigreg, emb, cfg):
    beta = cfg["loss"]["beta"]
    sig_w = cfg["loss"]["sigreg"]
    z, kl = model.idm(emb)  # (B, T-1, z_dim), one latent action per transition

    pred = model.predict(emb[:, :-1], z)  # (B, T-1, D)

    distance = F.l1_loss if cfg["loss"].get("prediction") == "l1" else F.mse_loss
    tf = distance(pred.float(), emb[:, 1:].float())  # every transition of the clip
    rollout = rollout_terms(model, emb, z, cfg["loss"]["rollout_steps"], cfg["loss"]["rollout_context"], distance)

    sig = sigreg(rearrange(emb.float(), "b t d -> t b d"))  # per frame across clips

    loss = tf + sum(rollout) + (beta * kl) + (sig_w * sig)

    return {"loss": loss, "tf": tf, "kl": kl, "sigreg": sig} | {
        f"rollout_{k}": term for k, term in enumerate(rollout, start=2)
    }


def rollout_terms(model, emb, z, steps, w, distance=F.mse_loss):
    """Rollout with a sliding window: every w consecutive real states of the clip, followed by at least steps states, start
    a rollout (T - w - steps + 1 starts). Each step predicts the next state, then the window slides: the oldest state
    leaves, the prediction enters, detached (last-gradient only, Terver et al. 2025). L_k = error on the state predicted
    at step k, k = 2..steps (L_1 is tf).
    emb: (B, T, D), z: (B, T-1, z_dim) the latent actions of the true transitions, distance: mse or l1, as tf
    """
    if steps == 1:
        return []
    T = emb.size(1)
    if w + steps > T:
        raise ValueError(f"rollout_context {w} + rollout_steps {steps} > clip_len {T}")
    starts = range(T - w - steps + 1)
    ctx = torch.cat([emb[:, i : i + w] for i in starts])  # (B * starts, w, D)
    terms = []
    for k in range(1, steps + 1):
        lat = torch.cat([z[:, i + k - 1 : i + k - 1 + w] for i in starts])
        pred = model.predict(ctx, lat)[:, -1]
        if k > 1:
            target = torch.cat([emb[:, i + w + k - 1] for i in starts])
            terms.append(distance(pred.float(), target.float()))
        ctx = torch.cat([ctx[:, 1:], pred[:, None].detach()], dim=1)
    return terms
