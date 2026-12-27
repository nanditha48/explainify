"""
Prepare the base model for training (Stage 6). Run with the TRAINING venv:

    training/.venv/bin/python -m training.scripts.prepare_model

1. Chat template. The downloaded Llama 3.2 tokenizer's template adds "Cutting Knowledge Date … Today
   Date: <today>" to every system message; Ollama's llama3 template (what Explainify runs) adds
   nothing. Training on one rendering and serving another is a silent train/serve skew (and today's
   date would make the training text change from day to day). So the training copy gets a template
   that renders exactly what Ollama renders for a system + user (+ assistant) chat without tools:

       <|begin_of_text|><|start_header_id|>system<|end_header_id|>\\n\\n{system}<|eot_id|>
       <|start_header_id|>user<|end_header_id|>\\n\\n{user}<|eot_id|>
       <|start_header_id|>assistant<|end_header_id|>\\n\\n{answer}<|eot_id|>

   The weights are not copied: the training directory HARD-links the downloaded file (same bytes,
   no extra disk; Ollama refuses a symlink that points outside the model folder).

2. A 4-bit copy of the same weights (MLX affine quantisation, group size 64) for the QLoRA-style
   run: LoRA adapters trained on a quantised, frozen base. NOT NF4: bitsandbytes' NF4 and double
   quantisation need CUDA; MLX quantisation is the Apple-silicon equivalent idea, a different format.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
DOWNLOAD = MODELS / "Llama-3.2-1B-Instruct-bf16"  # mlx-community/Llama-3.2-1B-Instruct-bf16
BASE = MODELS / "llama32-1b-explainify"
BASE_4BIT = MODELS / "llama32-1b-explainify-4bit"

CHAT_TEMPLATE = (
    "{{- bos_token }}"
    "{%- for m in messages %}"
    "<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n{{ m['content'] }}<|eot_id|>"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if not (DOWNLOAD / "model.safetensors").exists():
        sys.exit(f"Download the base model first (2.48 GB): see training/README.md. Missing {DOWNLOAD}")
    BASE.mkdir(parents=True, exist_ok=True)
    for f in DOWNLOAD.iterdir():
        if f.name.endswith(".safetensors"):
            link = BASE / f.name
            if link.is_symlink():
                link.unlink()
            if not link.exists():
                os.link(f, link)
        elif f.is_file() and f.name not in ("tokenizer_config.json", "chat_template.jinja"):
            shutil.copy2(f, BASE / f.name)
    config = json.loads((DOWNLOAD / "tokenizer_config.json").read_text())
    config["chat_template"] = CHAT_TEMPLATE
    (BASE / "tokenizer_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    rendered = tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                                       tokenize=False, add_generation_prompt=True)
    expected = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|>"
                "<|start_header_id|>user<|end_header_id|>\n\nU<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    assert rendered == expected, repr(rendered)

    if not (BASE_4BIT / "model.safetensors").exists():
        subprocess.run([sys.executable, "-m", "mlx_lm", "convert", "--hf-path", str(BASE), "--mlx-path", str(BASE_4BIT),
                        "-q", "--q-bits", "4", "--q-group-size", "64"], check=True)
        (BASE_4BIT / "tokenizer_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    record = {"source_repo": "mlx-community/Llama-3.2-1B-Instruct-bf16", "license": "Llama 3.2 Community License",
              "weights_sha256": sha256(DOWNLOAD / "model.safetensors"), "chat_template": CHAT_TEMPLATE,
              "base": str(BASE.relative_to(MODELS.parent)), "base_4bit": str(BASE_4BIT.relative_to(MODELS.parent)),
              "sizes_bytes": {"bf16": (DOWNLOAD / "model.safetensors").stat().st_size,
                              "4bit": sum(p.stat().st_size for p in BASE_4BIT.glob("*.safetensors"))}}
    out = Path(__file__).resolve().parents[1] / "experiments" / "base-model.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
