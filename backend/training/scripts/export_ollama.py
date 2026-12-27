"""
Make a model servable by Explainify's existing Ollama client (Stage 6). Run with the TRAINING venv:

    training/.venv/bin/python -m training.scripts.export_ollama --base                        # explainify-base-1b
    training/.venv/bin/python -m training.scripts.export_ollama --experiment lora-r16-bf16    # explainify-ft-1b

The fine-tuned model is the base weights with the SELECTED LoRA checkpoint fused in
(W' = W + scale · B·A), saved as safetensors, then imported into Ollama with `ollama create`.
Both 1B models are imported the same way and quantised the same way (q8_0: near-lossless at this
size), so a base-vs-fine-tuned difference is the fine-tuning, not the conversion.

The Modelfile uses Ollama's own llama3 chat template (copied from the installed llama3.1 at export
time and recorded), which the training template was built to match (scripts/prepare_model.py).

Selecting the model in Explainify needs no new code: EXPLAINIFY_MODEL=explainify-ft-1b. The default
stays llama3.1.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT.parent
QUANTIZE = "q8_0"
STOPS = ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]


def ollama_template() -> str:
    return subprocess.run(["ollama", "show", "llama3.1", "--template"], capture_output=True, text=True, check=True).stdout


def create(name: str, weights_dir: Path, record_path: Path, extra: dict) -> None:
    template = ollama_template()
    modelfile = f'FROM {weights_dir}\nTEMPLATE """{template}"""\n' + "".join(f'PARAMETER stop "{s}"\n' for s in STOPS)
    with tempfile.TemporaryDirectory() as tmp:
        mf = Path(tmp) / "Modelfile"
        mf.write_text(modelfile)
        subprocess.run(["ollama", "create", name, "-f", str(mf), "-q", QUANTIZE], check=True)
    listing = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout
    line = next((ln for ln in listing.splitlines() if ln.startswith(name + ":") or ln.split()[:1] == [name]), "")
    record = {"ollama_model": name, "ollama_id": line.split()[1] if line else None,
              "ollama_size": " ".join(line.split()[2:4]) if line else None, "quantize": QUANTIZE,
              "from": str(weights_dir.relative_to(BACKEND)), "stops": STOPS, "template_source": "ollama show llama3.1 --template",
              **extra}
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", action="store_true", help="import the unmodified base model")
    parser.add_argument("--experiment", help="experiments/<name> whose selected checkpoint is fused")
    parser.add_argument("--name", help="Ollama model name (default explainify-base-1b / explainify-ft-1b)")
    args = parser.parse_args()
    if args.base:
        base = ROOT / "models" / "llama32-1b-explainify"
        create(args.name or "explainify-base-1b", base, ROOT / "experiments" / "ollama-base.json", {"adapter": None})
        return
    if not args.experiment:
        sys.exit("--base or --experiment")
    exp = ROOT / "experiments" / args.experiment
    metrics = json.loads((exp / "metrics.json").read_text())
    config = metrics["config"]
    staged = exp / "selected"
    staged.mkdir(exist_ok=True)
    shutil.copy(exp / "adapters" / "adapter_config.json", staged / "adapter_config.json")
    shutil.copy(exp / "adapters" / "selected_adapters.safetensors", staged / "adapters.safetensors")
    fused = exp / "fused"
    cmd = [sys.executable, "-m", "mlx_lm", "fuse", "--model", str(BACKEND / config["model"]),
           "--adapter-path", str(staged), "--save-path", str(fused)]
    if "4bit" in config["model"]:
        cmd.append("--dequantize")  # Ollama imports full-precision safetensors and quantises them itself
    subprocess.run(cmd, check=True)
    # the fused copy must carry the Ollama-equivalent template too (for MLX-side generation)
    shutil.copy(BACKEND / config["model"] / "tokenizer_config.json", fused / "tokenizer_config.json")
    create(args.name or "explainify-ft-1b", fused, exp / "ollama.json",
           {"adapter": f"experiments/{args.experiment}/adapters/selected_adapters.safetensors",
            "selected_checkpoint": metrics["selected_checkpoint"]})


if __name__ == "__main__":
    main()
