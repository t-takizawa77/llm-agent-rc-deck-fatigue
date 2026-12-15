# LLM tool-calling demo and LoRA training script for bridge-deck fatigue analysis

This repository accompanies the paper "[PAPER TITLE]".
It contains

- `llm_demo.py` – the LLM tool-calling layer (agent loop) with **demo tools** that return fictitious sample values, and
- `lora.py` – the LoRA training script and the extraction (inference) script for reading girder spacing from cross-sectional drawings with Llama 3.2 Vision.

**All bridge names, IDs and values returned by the demo tools are fictitious sample values. They do not describe any real bridge.**

## What is included and what is not

| Included | Not included (reason) |
|---|---|
| Agent loop with the two dialogue formats (prompt-based / harmony) | Real data of the bridge inventory database: bridge IDs, real bridge names, dimensions, inspection (damage) records, drawings, values obtained from the database (the database is a paid, licensed service) |
| System prompt and introductory part of the user prompt (English translation) | Code that accesses the database, API endpoints, credentials |
| Machine-readable schemas of the seven tools, with plain field names and with field names that include units | LoRA adapter weights (trained on drawings from the database) |
| Seven demo tools with the same input/output format as in the study | Drawings used for training and evaluation |
| Warning-type argument checks | Evaluation scripts and grading results that contain database values |
| LoRA training script (incl. the fixes for mlx-vlm 0.3.3) and extraction script | |
| Data format of the training data and one dummy example (synthetic drawing) | |

## Environment

- Apple silicon Mac (MLX)
- Python 3.11
- mlx 0.30.0, mlx-lm 0.29.1, mlx-vlm 0.3.3, transformers 4.55.4, openai-harmony 0.0.8 (see `requirements.txt`)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Model weights are not included. They are downloaded from Hugging Face on first use:

| Model | Hugging Face repository |
|---|---|
| gpt-oss-120b (8-bit, MLX) | `lmstudio-community/gpt-oss-120b-MLX-8bit` |
| Gemma 3 27B | `mlx-community/gemma-3-27b-it-bf16` |
| Llama 3.2 90B Vision (4-bit) | `mlx-community/Llama-3.2-90B-Vision-Instruct-4bit` |

## 1. LLM tool-calling demo (`llm_demo.py`)

```bash
# prompt-based format, gpt-oss-120b, reasoning effort high
python llm_demo.py --model gpt-oss-120b --format prompt --reasoning high

# harmony format (gpt-oss-120b only), field names with units, argument checks on
python llm_demo.py --model gpt-oss-120b --format harmony --reasoning medium --units --check

# Gemma 3 27B (prompt-based format only)
python llm_demo.py --model gemma-3-27b --units

# write both schema versions as JSON files
python llm_demo.py --dump-schemas schemas/
```

| Option | Meaning | Default |
|---|---|---|
| `--model` | language core: `gpt-oss-120b` or `gemma-3-27b` | `gpt-oss-120b` |
| `--format` | `prompt` (prompt-based) or `harmony` | `prompt` |
| `--reasoning` | reasoning effort of gpt-oss-120b: `high` / `medium` / `low` | `high` |
| `--units` | use the field names with units (e.g. `girder_distances_mm`) | off |
| `--check` | enable the warning-type argument checks | off |
| `--max-turns` | maximum number of turns | 15 |
| `--max-tokens` | maximum number of generated tokens per turn | 300,000 |

Decoding is greedy (temperature 0). One run is executed for the given options.

**Dialogue formats**

| | prompt-based | harmony |
|---|---|---|
| Tool definitions | text in the user prompt | schemas in the system/developer messages |
| Tool calls | JSON object in the reply | `commentary` channel, `to=functions.<name>` |
| Tool results | user message | tool message |
| Reasoning of past turns | not kept in the history | kept in the history |

**Argument checks (warning type).** With `--check`, two checks are applied: (1) `girder_distances` passed to `calculate_real_load_positions` / `calculate_load_node_position` do not look like millimetres, and (2) `span_lengths` is not a multiple of the mesh unit `n_decks × 2 × 0.2 m`. The tool is still executed; the warning is returned together with the result.

**Demo tools.** The sample scenario asks for the fatigue analysis of the fictitious "Sample Bridge". The search returns two candidates; the inspection record of one of them (deck cracking in slabs 1–3 of 3) narrows them down and defines the water-stagnation area. `read_bridge_cross_section` returns a fixed sample girder spacing because the trained adapter is not released. `run_fatigue_analysis` does not run an analysis: it checks the received parameter set against the schema, saves it as `run_fatigue_analysis_params.json` and returns a receipt.

**Logs.** Each run writes a directory under `logs/` with `settings.json`, `turns.jsonl` (per turn: raw output, reasoning trace, tool name, arguments, tool result, argument-check warnings, generation time and turn time) and `run_fatigue_analysis_params.json`.

## 2. LoRA training and extraction (`lora.py`)

```bash
# training (the dummy example only shows the data format)
python lora.py train --dataset data/example --output adapters/adapters.safetensors

# extraction with a trained adapter
python lora.py extract --adapter adapters --image data/example/images/dummy_cross_section.png --n-girders 4
```

Settings: rank 10, alpha 0.1 (multiplied directly, not alpha/r), dropout 0.1, Adam with a constant learning rate of 1e-4, batch size 1, 3 epochs, seed 42. LoRA is applied to every linear layer of the language model (`q_proj`, `k_proj`, `v_proj`, `o_proj` of the self- and cross-attention layers, `gate_proj`, `up_proj`, `down_proj`); `lm_head` and the vision encoder are frozen. The loss is the cross-entropy over all tokens. Extraction uses greedy decoding with at most 256 tokens.

mlx-vlm 0.3.3 needs three fixes to train Llama 3.2 Vision. `lora.py` applies them at run time without modifying the installed package:

1. `prepare_inputs` is called positionally in the training dataset, so the prompts are passed as `audio`;
2. `lora.main()` builds prompts without the `<|image|>` token (`num_images` is not passed);
3. the training loss uses an untrimmed 2-D attention mask; a 4-D causal + padding mask is used instead.

**Training data format.** A directory with `data.jsonl`; one JSON object per line:

```json
{"images": "path/to/drawing.png",
 "messages": [{"role": "user", "content": "<prompt with the number of girders>"},
              {"role": "assistant", "content": "<girder distances>"}]}
```

`data/example/` contains one dummy example with a synthetic drawing. The drawings used in the study are not included.

## Correspondence with the paper

| Paper | Repository |
|---|---|
| Table 2 (tools and their inputs/outputs) | `TOOLS`, demo tool functions in `llm_demo.py` |
| Appendix D (field names with units) | `UNIT_FIELD_NAMES` in `llm_demo.py`, `--units` |
| Section 4.5 (argument checks) | `check_arguments` in `llm_demo.py`, `--check` |
| Table A2 (LoRA settings) | `TrainConfig` in `lora.py` |
| [Section of the dialogue formats] | `--format`, `HarmonyChat` in `llm_demo.py` |

## License and citation

This repository is licensed under the MIT License (see `LICENSE`).

Parts of `lora.py` are adapted from [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) v0.3.3, which is licensed under the MIT License (see `THIRD_PARTY_LICENSES.txt`).

Please cite the paper (see `CITATION.cff`).
