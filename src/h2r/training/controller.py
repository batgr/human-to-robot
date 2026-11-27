"""Train the controller (real action + current state -> the IDM's latent action) for a frozen world model, on episodes
with actions, and measure it on the test episodes as Garrido et al. 2026 (h2r.metrics.control): the rollouts with the
controller against those with the IDM
"""

import math
import time
from pathlib import Path

import torch

from h2r.data.artifacts import active_root, atomic_file, fingerprint, provenance, sha256, shards
from h2r.data.dataset import decode, download, read_episodes, windows
from h2r.metrics.control import ControlledRollout
from h2r.models.controller import build_controller
from h2r.models.jepa import load_world_model
from h2r.training.utils import (
    build_optimizer,
    log,
    open_run,
    optimizer_step,
    progress,
    save_checkpoint,
    setup,
    trainable_state,
)


@torch.no_grad()
def encode_episodes(model, episodes, device, autocast, chunk=64):
    """Episodes of T_e frames each (they may differ in length: DROID) -> s: [(T_e, ...)] the world model's states in
    fp16, a: [(T_e - 1, act_dim)] the real actions"""
    assert all(
        len(ep["actions"]) == len(ep["frames"]) - 1 for ep in episodes
    ), "one action per transition"
    states = []
    for ep in episodes:
        px = decode(ep["frames"])
        with autocast:
            emb = torch.cat(
                [
                    model.encode(px[i : i + chunk][None].to(device))[0]
                    for i in range(0, len(px), chunk)
                ]
            )
        states.append(emb.half().cpu())
    return {
        "s": states,
        "a": [torch.tensor(ep["actions"], dtype=torch.float32) for ep in episodes],
    }


def as_list(value):
    """One dataset or several: data.root, data.hf_repo, data.test_root"""
    return value if isinstance(value, list) else [value]


def encoded(model, cfg, root, split, device, autocast):
    """Cache the encoding of these exact shards with this checkpoint and numerical precision."""
    files = shards(root, split)
    if not files:
        raise ValueError(f"no {split} shards in {root}")
    run = Path(cfg["world_model"])
    source = getattr(model, "encoding_source", None)
    if source is None:
        source = {"checkpoint": sha256(run / cfg.get("checkpoint", "best.pt")), "config": sha256(run / "config.yaml")}
    key = fingerprint({
        "format": 1,
        "shards": [(p.name, sha256(p)) for p in files],
        "model": source,
        "precision": cfg.get("precision"),
        "autocast": str(getattr(autocast, "fast_dtype", None)),
        "device": device.type,
        "split": split,
    })
    path = Path(cfg["data"]["cache"]) / run.name / f"{split}-{key}.pt"
    if not path.exists():
        print(f"encoding the {split} episodes of {root} with {cfg['world_model']}")
        out = {"s": [], "a": []}
        for shard in files:  # one at a time: a split of JPEGs would fill the RAM
            part = encode_episodes(model, read_episodes(shard), device, autocast)
            for k in out:
                out[k].extend(part[k])
        with atomic_file(path) as tmp:
            torch.save(out, tmp)
        return out
    return torch.load(path)


def transitions(data):
    """Every transition of every episode: s (M, ...) the state it starts from, a (M, act_dim), mu (M, z_dim)"""
    return (
        torch.cat([s[:-1] for s in data["s"]]),
        torch.cat(data["a"]),
        torch.cat(data["mu"]),
    )


def controller_loss(ctrl, s, a, mu):
    """L2 to the IDM's latent action, summed over its dimensions (Garrido et al. 2026); s: (B, D)"""
    return (ctrl(a, s.float()).float() - mu).pow(2).sum(-1).mean()


@torch.no_grad()
def evaluate(model, ctrl, data, cfg, device, autocast, split):
    """{split}/loss: the controller's loss on every transition; {split}_rollout/: ControlledRollout on the windows of
    the episodes"""
    ctrl.eval()
    s, a, mu = transitions(data)
    loss, chunk = 0.0, 4096
    for i in range(0, len(a), chunk):
        with autocast:
            loss += controller_loss(
                ctrl, *(x[i : i + chunk].to(device) for x in (s, a, mu))
            ).item() * len(a[i : i + chunk])
    control = ControlledRollout()
    win = windows(data, cfg["horizon"])
    for i in range(0, len(win["a"]), cfg["batch_size"]):
        batch = {
            k: v[i : i + cfg["batch_size"]].to(device).float() for k, v in win.items()
        }
        with autocast:
            control.update(model, ctrl, batch["s"], batch["mu"], batch["a"])
    ctrl.train()
    return {f"{split}/loss": loss / len(a)} | {
        f"{split}_rollout/{k}": v for k, v in control.compute().items()
    }


def train(cfg):
    if not cfg["world_model"]:
        raise ValueError(
            "world_model: the run of the world model, e.g. --set world_model=outputs/wm-..."
        )
    device, autocast = setup(cfg)

    roots = as_list(cfg["data"]["root"])
    test_roots = as_list(cfg["data"].get("test_root") or roots)
    repos = as_list(cfg["data"]["hf_repo"])
    revisions = as_list(cfg["data"].get("revision"))
    if len(revisions) == 1:
        revisions *= len(roots)
    for repo, root, revision in zip(repos, roots, revisions, strict=True):
        download(repo, root, revision=revision)
    versions = {root: active_root(root) for root in dict.fromkeys(roots + test_roots)}
    cfg = cfg | {"datasets": {str(root): provenance(path) for root, path in versions.items()}}
    model, wm_cfg = load_world_model(cfg["world_model"], device, cfg["checkpoint"])
    cfg["world_model_sha256"] = model.encoding_source["checkpoint"]

    def episodes(root, split):
        data = encoded(model, cfg, versions[root], split, device, autocast)
        with (
            torch.no_grad(),
            autocast,
        ):  # the IDM's latent actions of every transition (eval: z = mu)
            data["mu"] = [
                model.idm(s[None].to(device).float())[0][0].float().cpu()
                for s in data["s"]
            ]
        return data

    def pooled(split):
        sets = [episodes(root, split) for root in roots]
        return {k: sum((data[k] for data in sets), []) for k in sets[0]}

    train_set, val_set = pooled("train"), pooled("val")
    s, a, mu = (x.to(device) for x in transitions(train_set))

    ctrl = build_controller(cfg["model"], wm_cfg).to(device)
    ctrl.set_action_stats(a)
    opt, sched = build_optimizer(ctrl, cfg["optim"], cfg["iterations"])

    run_dir, wandb_run = open_run(cfg)
    print(
        f"run: {run_dir} | device: {device} | world model: {cfg['world_model']} | "
        f"controller params: {sum(p.numel() for p in ctrl.parameters())} | train transitions: {len(a)}"
    )

    gen = torch.Generator().manual_seed(cfg["seed"])
    best, total, t0 = math.inf, 0.0, time.time()
    for step in range(1, cfg["iterations"] + 1):
        idx = torch.randint(len(a), (cfg["batch_size"],), generator=gen).to(device)
        with autocast:
            loss = controller_loss(ctrl, s[idx], a[idx], mu[idx])
        optimizer_step(loss, ctrl, opt, sched)
        total += loss.detach()

        if step % cfg["log_every"] == 0:
            n = cfg["log_every"]
            metrics = {"train/loss": total.item() / n} | progress(sched, n, time.time() - t0, cfg["batch_size"])
            log(run_dir, step, metrics, wandb_run)
            total, t0 = 0.0, time.time()

        if step % cfg["eval_every"] == 0 or step == cfg["iterations"]:
            metrics = evaluate(model, ctrl, val_set, cfg, device, autocast, "val")
            log(run_dir, step, metrics, wandb_run)
            if metrics["val/loss"] < best:
                best = metrics["val/loss"]
                save_checkpoint(run_dir / "best.pt", model=trainable_state(ctrl), step=step, val_loss=best)
            t0 = time.time()

    # the test split, once, with the best controller (selected on val)
    ctrl.load_state_dict(torch.load(run_dir / "best.pt", map_location=device)["model"])
    ctrl.eval()
    for root in test_roots:
        name = f"test_{Path(root).name}"
        test_set = episodes(root, "test")
        metrics = evaluate(model, ctrl, test_set, cfg, device, autocast, name)
        log(run_dir, cfg["iterations"], metrics, wandb_run)
    if wandb_run is not None:
        wandb_run.finish()
