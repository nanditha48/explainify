"""
LoRA / QLoRA-style supervised fine-tuning with MLX-LM (Stage 6). Run with the TRAINING venv:

    training/.venv/bin/python -m training.scripts.train training/configs/lora.yaml

What it does, beyond `mlx_lm lora`:
  * records every train-loss and validation-loss report (mlx-lm's `run()` replaces any callback, so
    this calls its `train_model` directly with a recording callback);
  * keeps every checkpoint (`save_every`), and selects the one with the LOWEST VALIDATION LOSS as
    the result (the only hyperparameter choice made, and it uses validation data only);
  * applies the per-task SAMPLING WEIGHTS of datasets/sft/sampling.json (RAG x3) by listing an
    example's index `weight` times in a view of the dataset; the records themselves stay unique;
  * measures VALIDATION LOSS PER TASK (explain, quiz, rag) before training (the untouched base: LoRA's
    B matrices start at zero) and with the selected checkpoint;
  * writes experiments/<name>/metrics.json: the config, dataset hashes, library versions, seed,
    trainable-parameter count, wall time, peak memory, both loss curves and the selected checkpoint.

Loss: cross-entropy on the ASSISTANT tokens only (`mask_prompt: true`). The prompt (system rules,
topic, sources) is context, not something the model should learn to write.
"""

import hashlib
import json
import shutil
import sys
import time
import types
from pathlib import Path

import mlx.core as mx
import mlx.optimizers  # noqa: F401  (imported for its side effect in mlx-lm's schedule builder)
import numpy as np
import yaml
from mlx.utils import tree_flatten
from mlx_lm import __version__ as mlx_lm_version
from mlx_lm.lora import CONFIG_DEFAULTS, train_model
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import CacheDataset, ChatDataset, load_dataset
from mlx_lm.tuner.trainer import evaluate
from mlx_lm.utils import load

BACKEND = Path(__file__).resolve().parents[2]


class Recorder(TrainingCallback):
    def __init__(self, log):
        self.train, self.val, self.log = [], [], log

    def on_train_loss_report(self, info: dict):
        row = {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in info.items()}
        self.train.append(row)
        self.log(f"iter {row['iteration']}: train loss {row['train_loss']:.4f}, lr {row['learning_rate']:.2e}, "
                 f"{row['tokens_per_second']:.0f} tok/s, peak {row['peak_memory']:.2f} GB")

    def on_val_loss_report(self, info: dict):
        row = {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in info.items()}
        self.val.append(row)
        self.log(f"iter {row['iteration']}: VAL loss {row['val_loss']:.4f} ({row['val_time']:.1f}s)")


class WeightedView:
    """Looks like an mlx-lm ChatDataset, but index i maps to example index_map[i], so an example with
    weight 3 is drawn three times per pass. CacheDataset tokenises each view index once."""

    def __init__(self, base: ChatDataset, index_map: list[int]):
        self.base, self.index_map = base, index_map

    def __getitem__(self, i: int):
        return self.base[self.index_map[i]]

    def process(self, d):
        return self.base.process(d)

    def __len__(self):
        return len(self.index_map)


def per_task_val_loss(model, records: list[dict], tokenizer, args) -> dict:
    model.eval()
    out = {}
    for task in sorted({r["task"] for r in records}):
        subset = ChatDataset([r for r in records if r["task"] == task], tokenizer, mask_prompt=args.mask_prompt)
        out[task] = round(float(evaluate(model, CacheDataset(subset), batch_size=1, num_batches=-1,
                                          max_seq_length=args.max_seq_length)), 4)
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(config_path: str) -> None:
    config = yaml.safe_load(Path(config_path).read_text())
    name = config.pop("name")
    out = BACKEND / "training" / "experiments" / name
    if out.exists():
        sys.exit(f"{out} exists: experiments are never overwritten. Choose a new name.")
    adapters = out / "adapters"
    adapters.mkdir(parents=True)
    log_file = (out / "train.log").open("w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    args = {**CONFIG_DEFAULTS, **config, "adapter_path": str(adapters), "train": True, "test": False}
    args["model"], args["data"] = str(BACKEND / args["model"]), str(BACKEND / args["data"])
    args = types.SimpleNamespace(**args)
    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    shutil.copy(config_path, out / "config.yaml")

    model, tokenizer = load(args.model)
    total_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    train_set, valid_set, _ = load_dataset(args, tokenizer)
    data_dir = Path(args.data)
    train_records = [json.loads(x) for x in (data_dir / "train.jsonl").read_text().splitlines() if x.strip()]
    valid_records = [json.loads(x) for x in (data_dir / "valid.jsonl").read_text().splitlines() if x.strip()]
    sampling = json.loads((data_dir / "sampling.json").read_text())
    weights = sampling["weights"]
    index_map = [i for i, r in enumerate(train_records) for _ in range(weights[r["task"]])]
    weighted = WeightedView(train_set, index_map)
    assert len({r["id"] for r in train_records}) == len(train_records), "train records must be unique"
    assert not {r["id"] for r in train_records} & {r["id"] for r in valid_records}, "train/validation overlap"
    log(f"{name}: {len(train_records)} unique train examples, {len(weighted)} draws per epoch "
        f"(weights {weights}), {len(valid_records)} validation, model {config['model']}")
    val_by_task_before = per_task_val_loss(model, valid_records, tokenizer, args)
    log(f"validation loss per task before training: {val_by_task_before}")

    recorder = Recorder(log)
    mx.reset_peak_memory()
    started = time.perf_counter()
    train_model(args, model, weighted, valid_set, recorder)
    wall = time.perf_counter() - started
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))

    # Checkpoint selection on validation loss only. mlx-lm saves {iteration:07d}_adapters.safetensors.
    # mlx-lm validates at micro-batch `it` BEFORE that step and reports iteration it-1, then saves after the
    # step. A report describes the checkpoint saved at `it` only if no optimizer update happened at `it`
    # (it % grad_accumulation_steps != 0). The final weights are validated once more here.
    saved = {int(p.name.split("_")[0]): p for p in adapters.glob("*_adapters.safetensors")}
    candidates = []
    for v in recorder.val:
        it = int(v["iteration"]) + 1
        if it in saved and it % args.grad_accumulation_steps != 0:
            candidates.append({"iteration": it, "val_loss": float(v["val_loss"]), "file": saved[it].name})
    final_val = float(evaluate(model, CacheDataset(valid_set), batch_size=1, num_batches=-1,
                               max_seq_length=args.max_seq_length))
    log(f"final weights (micro-batch {args.iters}): VAL loss {final_val:.4f}")
    candidates.append({"iteration": int(args.iters), "val_loss": final_val, "file": "adapters.safetensors"})
    best = min(candidates, key=lambda c: c["val_loss"])
    shutil.copy(adapters / best["file"], adapters / "selected_adapters.safetensors")

    model.load_weights(str(adapters / "selected_adapters.safetensors"), strict=False)
    val_by_task_after = per_task_val_loss(model, valid_records, tokenizer, args)
    log(f"validation loss per task with the selected checkpoint: {val_by_task_after}")
    metrics = {
        "name": name, "config": config, "seed": args.seed,
        "mlx_version": mx.__version__, "mlx_lm_version": mlx_lm_version,
        "data": {f: sha256_file(data_dir / f) for f in ("train.jsonl", "valid.jsonl", "sampling.json")},
        "examples": {"train_unique": len(train_records), "train_draws_per_epoch": len(weighted),
                     "validation": len(valid_records),
                     "train_by_task": {t: sum(r["task"] == t for r in train_records) for t in weights},
                     "validation_by_task": {t: sum(r["task"] == t for r in valid_records) for t in weights}},
        "sampling": sampling, "sampling_sha256": sha256_file(data_dir / "sampling.json"),
        "val_loss_by_task": {"before": val_by_task_before, "selected": val_by_task_after},
        "parameters": {"total_after_lora": int(total_params), "trainable": int(trainable),
                       "trainable_percent": round(100 * trainable / total_params, 3)},
        "wall_seconds": round(wall, 1), "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 3),
        "train_curve": recorder.train, "val_curve": recorder.val,
        "checkpoint_candidates": candidates,
        "selected_checkpoint": best,
        "initial_val_loss": recorder.val[0]["val_loss"] if recorder.val else None,
        "adapter_bytes": (adapters / "adapters.safetensors").stat().st_size,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    log(json.dumps({k: metrics[k] for k in ("parameters", "wall_seconds", "peak_memory_gb", "selected_checkpoint",
                                            "initial_val_loss", "val_loss_by_task")}))


if __name__ == "__main__":
    main(sys.argv[1])
