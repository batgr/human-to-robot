import contextlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F
from test_jepa import small_model


def test_rollout_terms_slide_a_window_of_real_then_predicted_states():
    """L_k = error on the state predicted at step k, from every window of w real states, each step reading the w last
    states, predictions included"""
    from h2r.training.world_model import rollout_terms

    model, D = small_model()
    T, w, steps = 8, 3, 3
    emb, z = torch.randn(2, T, D), torch.randn(2, T - 1, D)

    def unroll(i, k):
        """state predicted at step k from the real states i..i+w-1"""
        states = list(emb[:, i : i + w].unbind(1))
        for q in range(k):
            ctx = torch.stack(states[-w:], dim=1)
            states.append(model.predict(ctx, z[:, i + q : i + q + w])[:, -1])
        return states[-1]

    terms = rollout_terms(model, emb, z, steps=steps, w=w)
    assert len(terms) == 2  # L_2, L_3
    starts = range(T - w - steps + 1)
    for k, term in enumerate(terms, start=2):
        expected = torch.stack([unroll(i, k) for i in starts])
        target = torch.stack([emb[:, i + w + k - 1] for i in starts])
        assert torch.allclose(term, F.mse_loss(expected, target), atol=1e-5)
    assert rollout_terms(model, emb, z, steps=1, w=99) == []
    rollout_terms(model, emb, z, steps=5, w=3)  # 3 + 5 = T: one start
    for bad in [(6, 3), (2, 7)]:  # a window + its steps must fit in the clip
        with pytest.raises(ValueError):
            rollout_terms(model, emb, z, steps=bad[0], w=bad[1])


@pytest.fixture
def tiny_wm_cfg(tmp_path):
    """configs/training/world_model.yaml on 28 px clips of random JPEGs, a model of a few thousand parameters"""
    import io

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from h2r.cli import load

    rng = np.random.default_rng(0)

    def jpeg():
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (28, 28, 3), dtype=np.uint8)).save(buf, format="JPEG")
        return buf.getvalue()

    (tmp_path / "data" / "frames").mkdir(parents=True)
    for split, n in [("train", 6), ("val", 3)]:
        rows = [{"video": f"{split}{i}.mp4", "frames": [jpeg() for _ in range(6)]} for i in range(n)]
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data" / "frames" / f"{split}-00000.parquet")
    cfg = load("configs/training/world_model.yaml")
    D, Z = 16, 8
    cfg["model"] = {
        "embed_dim": D, "latent_action_dim": Z, "history_size": 2,
        "encoder": {"type": "vit", "image_size": 28, "patch_size": 14, "dim": 16, "depth": 1, "heads": 2},
        "projector": {"hidden_dim": 32, "output_dim": D},
        "predictor": {"dim": D, "num_frames": 8, "cond_dim": Z, "depth": 1, "heads": 2, "dim_head": 8, "mlp_ratio": 2},
        "pred_proj": {"input_dim": D, "hidden_dim": 32, "output_dim": D},
        "idm": {"dim": D, "z_dim": Z, "heads": 2},
    }
    cfg["data"] |= {"processed_dir": str(tmp_path / "data")}
    cfg["loss"] |= {"rollout_steps": 2, "rollout_from": 5, "rollout_context": 2}
    cfg["wandb"] = cfg["wandb"] | {"enabled": False}  # never a real W&B run from the tests
    cfg |= {"clip_len": 4, "stride": 1, "output_dir": str(tmp_path / "out"), "precision": "fp32", "batch_size": 4, "num_workers": 0,
            "iterations": 6, "log_every": 2, "eval_every": 2, "save_every": 2}
    return cfg


def test_validation_from_another_dataset(tiny_wm_cfg, tmp_path):
    """data.val_dir: validation clips from another dataset's val split, refused if they are training videos"""
    import shutil

    from h2r.training.world_model import build_loaders

    frames = Path(tiny_wm_cfg["data"]["processed_dir"]) / "frames"
    other = tmp_path / "other" / "frames"
    other.mkdir(parents=True)
    rows = [{"video": f"other{i}.mp4", "frames": pq.read_table(frames / "val-00000.parquet")["frames"][0].as_py()}
            for i in range(5)]
    pq.write_table(pa.Table.from_pylist(rows), other / "val-00000.parquet")
    cfg = tiny_wm_cfg | {"data": tiny_wm_cfg["data"] | {"val_dir": str(other.parent)}}
    _, val, train_eval = build_loaders(cfg, torch.device("cpu"))
    assert len(val.dataset) == 5 * 3 and len(list(train_eval.sampler)) == 15  # 5 videos x (6 - 4 + 1) clips

    shutil.copy(frames / "train-00000.parquet", other / "val-00000.parquet")  # training videos as validation
    with pytest.raises(ValueError, match="training videos"):
        build_loaders(cfg, torch.device("cpu"))


def test_train_world_model_and_resume(tiny_wm_cfg):
    """train writes the metrics and checkpoints; a resumed run continues from last.pt and drops the lines logged after it"""
    import json
    from pathlib import Path

    import yaml

    from h2r.training.world_model import train

    train(tiny_wm_cfg | {"iterations": 4, "save_every": 1})  # checkpoints between the evaluations too
    run = next(Path(tiny_wm_cfg["output_dir"]).iterdir())
    assert {"best.pt", "last.pt", "metrics.jsonl", "config.yaml"} | {f"step-{i}.pt" for i in range(5)} <= {p.name for p in run.iterdir()}
    assert [json.loads(line)["step"] for line in open(run / "metrics.jsonl")] == [2, 2, 4, 4]  # train and val lines

    with open(run / "metrics.jsonl", "a") as f:  # as if the run had logged step 5 then crashed before saving
        f.write(json.dumps({"step": 5, "loss/total": 0.0}) + "\n")
    saved = yaml.safe_load(open(run / "config.yaml"))
    assert 0 < saved["compute"]["forward_gflops_per_clip"] < saved["compute"]["step_gflops_per_clip"]
    assert saved["compute"]["total_flops"] == pytest.approx(saved["compute"]["step_gflops_per_clip"] * 1e9 * 4 * 4)  # batch, steps
    assert any("system/eval_s" in json.loads(line) for line in open(run / "metrics.jsonl"))
    assert saved["dataset"]["id"]
    assert saved["model"]["predictor"]["num_frames"] == saved["clip_len"] - 1  # from the data, not the model config
    yaml.safe_dump(saved | {"iterations": 6}, open(run / "config.yaml", "w"))
    train({"resume": str(run)})
    lines = [json.loads(line) for line in open(run / "metrics.jsonl")]
    assert [line["step"] for line in lines] == [2, 2, 4, 4, 6, 6]
    assert torch.load(run / "last.pt", weights_only=False)["step"] == 6
    assert not any("loss/rollout_2" in line for line in lines if line["step"] <= 4)
    assert any("loss/rollout_2" in line for line in lines if line["step"] == 6)  # k-step loss from step 5
    for line in (line for line in lines if "system/eval_s" in line):  # the same loss terms on both sides of the gap
        val = {k.split("/", 1)[1] for k in line if k.startswith("val/")}
        assert {"total", "tf", "kl", "sigreg"} <= val == {k.split("/", 1)[1] for k in line if k.startswith("train_eval/")}
        assert ("rollout_2" in val) == (line["step"] == 6)

    data = Path(tiny_wm_cfg["data"]["processed_dir"]) / "frames"
    (data / "train-extra.parquet").write_bytes((data / "train-00000.parquet").read_bytes())
    with pytest.raises(ValueError, match="dataset changed"):
        train({"resume": str(run)})


def test_gradient_shares_leaves_batchnorm_statistics_alone(tiny_wm_cfg):
    """The diagnostic runs in train mode right before best.pt / last.pt are written: it must not move the running stats"""
    from h2r.models.jepa import build_model
    from h2r.models.module import SIGReg
    from h2r.training.world_model import gradient_shares

    cfg = tiny_wm_cfg
    model = build_model(cfg["model"] | {"predictor": cfg["model"]["predictor"] | {"num_frames": cfg["clip_len"] - 1}})
    before = {n: b.clone() for n, b in model.named_buffers()}
    assert any("running_mean" in n for n in before)
    gradient_shares(model.train(), SIGReg(), torch.randint(0, 256, (4, cfg["clip_len"], 3, 28, 28)).float(), cfg,
                    contextlib.nullcontext())
    for n, b in model.named_buffers():
        assert torch.equal(b, before[n]), n


def test_resume_replays_the_batches_of_an_uninterrupted_run(tiny_wm_cfg):
    """Stopped at step 3 (mid-epoch: 6 clips, batch 4 -> 1 batch per epoch is too short, so batch 2 -> 3 per epoch)
    then resumed: same weights at step 6 as a run that never stopped"""
    from h2r.training.world_model import train

    cfg = tiny_wm_cfg | {"batch_size": 2, "iterations": 6, "eval_every": 3, "save_every": 0}
    train(cfg | {"output_dir": cfg["output_dir"] + "/continuous"})
    train(cfg | {"output_dir": cfg["output_dir"] + "/stopped", "iterations": 4})  # last.pt at step 3 (eval), then 4
    stopped = next(Path(cfg["output_dir"] + "/stopped").iterdir())
    import yaml
    saved = yaml.safe_load(open(stopped / "config.yaml"))
    ckpt = torch.load(stopped / "last.pt", weights_only=False)
    assert ckpt["step"] == 4
    yaml.safe_dump(saved | {"iterations": 6}, open(stopped / "config.yaml", "w"))
    train({"resume": str(stopped)})
    continuous = next(Path(cfg["output_dir"] + "/continuous").iterdir())
    a = torch.load(continuous / "last.pt", weights_only=False)["model"]
    b = torch.load(stopped / "last.pt", weights_only=False)["model"]
    for k in a:
        torch.testing.assert_close(a[k], b[k], msg=k)
