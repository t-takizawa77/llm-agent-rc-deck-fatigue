"""
lora.py -- LoRA fine-tuning of Llama 3.2 Vision for reading girder spacing from
cross-sectional drawings, and the extraction (inference) step.

    python lora.py train   --dataset data/example --output adapters/adapters.safetensors
    python lora.py extract --adapter adapters --image data/example/images/dummy_cross_section.png --n-girders 4

Settings (Table A2): rank 10, alpha 0.1 (multiplied directly, not alpha/r), dropout 0.1,
Adam with a constant learning rate of 1e-4, batch size 1, 3 epochs.
Target modules: every linear layer of the language model (q_proj, k_proj, v_proj,
o_proj of the self- and cross-attention layers, and gate_proj, up_proj, down_proj),
selected by mlx-vlm's find_all_linear_names(); lm_head and the vision encoder are frozen.
Loss: cross-entropy over all tokens of the sequence (mlx-vlm 0.3.3 does not pass
train_on_completions to the Trainer).

mlx-vlm 0.3.3 requires three fixes to train Llama 3.2 Vision (mllama).
These fixes are applied at runtime before training without modifying
the installed package.
"""

import argparse
import os
import random

import mlx.core as mx
import mlx.nn as nn
import numpy as np

MODEL_PATH = "mlx-community/Llama-3.2-90B-Vision-Instruct-4bit"
NUM_IMAGES = 1            # one drawing per sample (mllama supports one image)

PROMPT = """This is a cross-section of a bridge deck, girders, and possibly an abutment.
The bridge has {n_girders} girders, which may be spaced at different distances.
Distances between girders are drawn under the girders, often with '@' marks.
Please provide the {n_decks} distances between the girders."""


# ---------------------------------------------------------------------------
# Fixes for mlx-vlm 0.3.3 (Llama 3.2 Vision)
# ---------------------------------------------------------------------------
def apply_mlx_vlm_patches():
    import mlx_vlm
    import mlx_vlm.lora as vlm_lora
    import mlx_vlm.utils as vlm_utils
    from mlx_vlm.trainer import Trainer

    if mlx_vlm.__version__ != "0.3.3":
        print(f"warning: these fixes were written for mlx-vlm 0.3.3 (installed: {mlx_vlm.__version__})")

    # [1] Dataset.__getitem__ calls prepare_inputs(processor, images, prompts, image_token_index,
    #     resize_shape) positionally, but the signature is (processor, images, audio, prompts, ...),
    #     so the prompts are passed as `audio`.  Map the positional call to keywords.
    orig_prepare_inputs = vlm_utils.prepare_inputs

    def prepare_inputs(*args, **kwargs):
        if len(args) == 5 and not kwargs:
            processor, images, prompts, image_token_index, resize_shape = args
            return orig_prepare_inputs(processor, images=images, audio=None, prompts=prompts,
                                       image_token_index=image_token_index, resize_shape=resize_shape,
                                       add_special_tokens=False)
        return orig_prepare_inputs(*args, **kwargs)

    vlm_utils.prepare_inputs = prepare_inputs

    # Ensure that the chat template includes the image token
    # required to construct the cross-attention mask.
    orig_apply_chat_template = vlm_lora.apply_chat_template

    def apply_chat_template(*args, **kwargs):
        kwargs.setdefault("num_images", NUM_IMAGES)
        return orig_apply_chat_template(*args, **kwargs)

    vlm_lora.apply_chat_template = apply_chat_template

    # Construct a 4-D causal and padding attention mask
    # consistent with the trimmed input sequence.
    # Adapted from Trainer.loss_fn in mlx-vlm v0.3.3.
    # Copyright (c) 2025 Prince Canuma
    # Licensed under the MIT License.
    # https://github.com/Blaizzy/mlx-vlm
    # See THIRD_PARTY_LICENSES.txt for the full license text.
    def loss_fn(self, model, batch):
        pixel_values = batch["pixel_values"]
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        lengths = mx.sum(attention_mask, axis=1)
        labels = input_ids[:, 1:]
        batch_size, seq_length = input_ids.shape

        if self.train_on_completions:
            weight_mask = mx.ones_like(attention_mask)
            assistant_response_index = np.where(input_ids == self.assistant_id)[1]
            range_matrix = mx.repeat(mx.expand_dims(mx.arange(seq_length), 0), batch_size, axis=0)
            assistant_mask = range_matrix <= mx.array(assistant_response_index).reshape(-1, 1)
            weight_mask = mx.where(assistant_mask, mx.zeros_like(weight_mask), weight_mask)[:, 1:]
        else:
            weight_mask = None

        input_ids = input_ids[:, :-1]
        L = input_ids.shape[1]
        idx = mx.arange(L)
        causal = idx[:, None] >= idx[None, :]                 # (L, L), True = may attend
        pad = attention_mask[:, :L] > 0                       # (B, L)
        mask = causal[None, None, :, :] & pad[:, None, None, :]

        kwargs = {k: v for k, v in batch.items() if k not in ["input_ids", "pixel_values", "attention_mask"]}
        cam = kwargs.get("cross_attention_mask")
        if cam is not None and 0 in cam.shape:
            raise RuntimeError(f"cross_attention_mask has shape {cam.shape}: no <|image|> token in the prompt.")

        logits = model(input_ids, pixel_values, mask, **kwargs).logits.astype(mx.float32)
        if logits.shape[1] < labels.shape[1]:
            logits = mx.pad(logits, ((0, 0), (0, labels.shape[1] - logits.shape[1]), (0, 0)),
                            mode="constant", constant_values=-100)
        elif logits.shape[1] > labels.shape[1]:
            logits = logits[:, -labels.shape[1]:, :]

        length_mask = mx.arange(L)[None, :] < (lengths - 1)[:, None]   # (original length - 1) labels
        ce = nn.losses.cross_entropy(logits, labels, weights=weight_mask) * length_mask
        return ce.sum() / length_mask.sum()

    Trainer.loss_fn = loss_fn


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
class TrainConfig:
    """Arguments read by mlx_vlm.lora.main()."""
    def __init__(self, dataset, output_path, model_path=MODEL_PATH, seed=42):
        self.model_path = model_path
        self.dataset = dataset                 # directory with data.jsonl
        self.split = "train"
        self.image_resize_shape = None         # images go to the model's processor without resizing
        self.apply_chat_template = True
        self.learning_rate = 1e-4              # constant (no scheduler, no warm-up); optimizer: Adam
        self.batch_size = 1
        self.epochs = 3
        self.steps = 0                         # 0 = one pass over the dataset per epoch
        self.print_every = 10
        self.lora_rank = 10
        self.lora_alpha = 0.1
        self.lora_dropout = 0.1
        self.output_path = output_path         # "<directory>/<file>.safetensors"
        self.adapter_path = None
        self.save_after_epoch = True
        self.seed = seed


def train(args):
    apply_mlx_vlm_patches()
    from mlx_vlm.lora import main
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    cfg = TrainConfig(args.dataset, args.output, args.model, args.seed)
    # mlx_vlm.lora.main() does not set a seed: fix the LoRA initialisation and dropout here
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    mx.random.seed(cfg.seed)
    main(cfg)


# ---------------------------------------------------------------------------
# Extraction (greedy decoding, at most 256 tokens)
# ---------------------------------------------------------------------------
def extract(args):
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    model, processor = load(args.model, adapter_path=args.adapter)
    config = load_config(args.model)
    prompt = PROMPT.format(n_girders=args.n_girders, n_decks=args.n_girders - 1)
    formatted = apply_chat_template(processor, config, prompt, num_images=1)
    out = generate(model, processor, formatted, [args.image], temperature=0.0, max_tokens=256)
    print(out.text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dataset", default="data/example")
    t.add_argument("--output", default="adapters/adapters.safetensors")
    t.add_argument("--model", default=MODEL_PATH)
    t.add_argument("--seed", type=int, default=42)
    e = sub.add_parser("extract")
    e.add_argument("--adapter", required=True, help="directory with adapters.safetensors and adapter_config.json")
    e.add_argument("--image", required=True)
    e.add_argument("--n-girders", type=int, required=True)
    e.add_argument("--model", default=MODEL_PATH)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else extract(args)


if __name__ == "__main__":
    main()
