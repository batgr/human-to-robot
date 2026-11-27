# Adapted from LeWorldModel (https://github.com/lucas-maes/le-wm)
# Copyright (c) 2026 Lucas Maes — MIT License, see LICENSES/LeWM-MIT.txt
"""JEPA Implementation"""

import hashlib
from pathlib import Path

import torch
import yaml
from einops import rearrange
from torch import nn

from h2r.models.encoder import FrozenEncoder, ViTEncoder
from h2r.models.idm import IDM
from h2r.models.module import MLP, ARPredictor


class JEPA(nn.Module):

    def __init__(
        self,
        encoder,
        predictor,
        idm,
        projector=None,
        pred_proj=None,
        history_size=3,
    ):
        super().__init__()

        self.history_size = history_size  # inference: states seen by the predictor when unrolling
        self.encoder = encoder
        self.predictor = predictor
        self.idm = idm  # latent actions, fed directly to the predictor
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()

    def encode(self, pixels, **encoder_kwargs):
        """Encode observations into embeddings.
        pixels: (B, T, 3, H, W) in [0, 255]
        returns emb: (B, T, D) from the CLS token
        """

        pixels = pixels.float()
        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...")  # flatten for encoding
        tokens = self.encoder(pixels, interpolate_pos_encoding=True, **encoder_kwargs).last_hidden_state
        emb = self.projector(tokens[:, 0])  # cls token: (B*T, D)
        return rearrange(emb, "(b t) d -> b t d", b=b)

    def predict(self, emb, z):
        """Predict next state embedding
        emb: (B, T, D)
        z: (B, T, z_dim) latent actions
        """
        preds = self.predictor(emb, z)
        return self.pred_proj(preds.flatten(0, -2)).view_as(preds)

    ####################
    ## Inference only ##
    ####################

    @torch.no_grad()
    def rollout(self, emb, latents, actions, controller=None, history_size=None):
        """Imagine the future of real action sequences, the controller in the loop (Garrido et al. 2026, eq. 2)
        emb: (B, C, D) context states, the last one is the current state
        latents: (B, C - 1, z_dim) latent actions linking the context states
        actions: (B, S, H, act_dim) S sequences of H real actions, or of H latent actions when there is
            no controller (e.g. the IDM's, to evaluate the predictor alone)
        history_size: window of states the predictor reads, self.history_size by default (validation passes the
            training's rollout_context)
        returns the predicted states (B, S, H, D)
        """
        b, s, h = actions.shape[:3]
        emb = emb[:, None].expand(-1, s, -1, -1).flatten(0, 1)  # (B*S, C, D)
        z = latents[:, None].expand(-1, s, -1, -1).flatten(0, 1)  # (B*S, C - 1, z_dim)
        actions = actions.flatten(0, 1)
        for i in range(h):
            # the controller reads the state the action starts from (real, then predicted); z[k] leads from emb[k]
            step = (
                controller(actions[:, i], emb[:, -1])
                if controller
                else actions[:, i]
            )
            z = torch.cat([z, step[:, None]], dim=1)
            k = history_size or self.history_size
            pred = self.predict(emb[:, -k:], z[:, -k:])[:, -1:]
            emb = torch.cat([emb, pred], dim=1)
        return emb[:, -h:].unflatten(0, (b, s))


ENCODERS = {"frozen": FrozenEncoder, "vit": ViTEncoder}


def build_model(cfg):
    enc = dict(cfg["encoder"])
    encoder = ENCODERS[enc.pop("type")](**enc)
    projector = MLP(input_dim=enc["dim"], **cfg["projector"])  # on the CLS token
    return JEPA(
        encoder,
        ARPredictor(**cfg["predictor"]),
        IDM(**cfg["idm"]),
        projector,
        MLP(**cfg["pred_proj"]),
        history_size=cfg.get("history_size", 3),  # runs saved before the key: 3
    )


def load_world_model(run_dir, device, checkpoint="best.pt"):
    """Frozen world model of a training run (config.yaml + a checkpoint)"""
    run_dir = Path(run_dir)
    if not (run_dir / checkpoint).exists():
        raise FileNotFoundError(f"world_model: no {checkpoint} in {run_dir}")
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    model = build_model(cfg["model"]).to(device)
    with (run_dir / checkpoint).open("rb") as weights:
        # The cache key and weights must describe the same file, even if best.pt is replaced mid-run.
        model.encoding_source = {
            "checkpoint": hashlib.file_digest(weights, "sha256").hexdigest(),
            "encoder": cfg["model"]["encoder"],
            "projector": cfg["model"]["projector"],
            "backbone_revision": getattr(model.encoder.model.config, "_commit_hash", None),
        }
        weights.seek(0)
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=False)["model"], strict=False)
    model.eval().requires_grad_(False)
    return model, cfg
