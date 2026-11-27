"""Command line"""

import argparse
import importlib

import yaml

GROUPS = {
    "data": {
        "collect": (
            "h2r.data.sim:collect",
            "configs/data/sim.yaml",
            "robosuite episodes -> raw videos, states and simulator data",
        ),
        "extract": (
            "h2r.data.prepare:extract",
            "configs/data/config.yaml",
            "raw videos -> frame shards",
        ),
        "resplit": (
            "h2r.data.prepare:resplit",
            "configs/data/sim.yaml",
            "write new scene splits from existing simulator frame shards (--set source_dir=...)",
        ),
        "droid": (
            "h2r.data.droid:download",
            "configs/data/droid.yaml",
            "DROID episodes (LeRobot) -> one folder per episode: video + state.parquet",
        ),
        "push": (
            "h2r.data.prepare:push",
            "configs/data/config.yaml",
            "frame shards -> Hugging Face Hub",
        ),
    },
    "train": {
        "wm": (
            "h2r.training.world_model:train",
            "configs/training/world_model.yaml",
            "",
        ),
        "controller": (
            "h2r.training.controller:train",
            "configs/training/controller.yaml",
            "real action + state -> latent action, for a trained world model",
        ),
    },
    "plan": {
        "run": (
            "h2r.plan:run",
            "configs/planning/robosuite.yaml",
            "closed-loop episodes in robosuite: random, scripted, recorded, zero or CEM policy",
        ),
        "offline": (
            "h2r.plan:offline",
            "configs/planning/offline.yaml",
            "CEM and its cost on windows of recorded episodes: gates, hit rate, known case, Δxyz verdict",
        ),
    },
}


def load(path):
    """YAML config, every value ending in .yaml replaced by the content of that file"""
    cfg = yaml.safe_load(open(path))
    return {
        k: load(v) if isinstance(v, str) and v.endswith(".yaml") else v
        for k, v in cfg.items()
    }


def override(cfg, pairs):
    """key=value pairs"""
    for pair in pairs:
        key, value = pair.split("=", 1)
        *path, last = key.split(".")
        d = cfg
        for k in path:
            d = d.setdefault(k, {})
        d[last] = load(value) if value.endswith(".yaml") else yaml.safe_load(value)
    return cfg


def main():
    parser = argparse.ArgumentParser(prog="h2r")
    groups = parser.add_subparsers(dest="group", required=True)
    for group, commands in GROUPS.items():
        sub = groups.add_parser(group).add_subparsers(dest="command", required=True)
        for name, (target, config, help) in commands.items():
            cmd = sub.add_parser(name, help=help)
            cmd.add_argument("--config", default=config)
            cmd.add_argument(
                "--set",
                nargs="+",
                action="extend",
                default=[],
                metavar="KEY=VALUE",
                help="override config values, e.g. --set raw_dir=data/raw fps=4",
            )
            cmd.set_defaults(target=target)

    args = parser.parse_args()
    module, fn = args.target.split(":")
    cfg = override(load(args.config), args.set) | {"config_path": args.config}
    getattr(importlib.import_module(module), fn)(cfg)


if __name__ == "__main__":
    main()
