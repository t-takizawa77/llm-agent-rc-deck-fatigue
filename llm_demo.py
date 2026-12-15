"""
llm_demo.py -- demo of the LLM tool-calling layer (agent loop) used in the paper.

The language model plans and calls seven tools step by step until the final
`run_fatigue_analysis` call.  All tools in this file are DEMO tools: they return
fictitious sample values in the same input/output format as the tools used in
the study.  No real bridge data, database access or trained adapter is included.

Two dialogue formats are implemented:
  - "prompt"  : prompt-based. The tool definitions are given as text in the user
                prompt, calls are JSON objects in the model's reply, results are
                returned as user messages, and the reasoning of past turns is not
                kept in the history.
  - "harmony" : OpenAI harmony format (gpt-oss only, openai-harmony 0.0.8).
                The schemas are given in the system/developer messages, calls are
                made on the commentary channel, results are returned as tool
                messages, and the reasoning is kept in the history.

Example:
    python llm_demo.py --model gpt-oss-120b --format harmony --reasoning high
    python llm_demo.py --model gemma-3-27b --units --check
"""

import argparse
import copy
import datetime
import json
import os
import re
import time

# ---------------------------------------------------------------------------
# Settings (defaults used in the paper)
# ---------------------------------------------------------------------------
MODELS = {
    "gpt-oss-120b": "lmstudio-community/gpt-oss-120b-MLX-8bit",
    "gemma-3-27b": "mlx-community/gemma-3-27b-it-bf16",
}
MAX_TURNS = 15            # maximum number of turns per run
MAX_TOKENS = 300_000      # maximum number of generated tokens per turn
TEMPERATURE = 0.0         # greedy decoding

# ---------------------------------------------------------------------------
# Prompts
# The original prompts used in the experiments were written in Japanese.
# Their English translations are provided below.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a highly capable assistant with the ability to use external tools (tool calling).
When specifying arguments for external tool calls, if the user has not provided a value, first try to estimate or obtain it by using available tools.
If no suitable tool is available, next try to infer the value logically.
If the value cannot be determined logically and a provisional value must be used, write the following information to memo.txt: function name/variable name: value, together with the reason for using that value.
Ask the user only when the value cannot be determined without asking them.
Whenever you receive a tool call response, you must use the output when answering the user's question.
When rerunning an analysis, refer to memo.txt and improve the arguments accordingly."""

# Introductory part of the user prompt (prompt-based format only)
USER_PROMPT_INTRO = """Using the functions provided below as references, first make a plan specifying which tools should be used, and in what order, to respond to the user's Question as appropriately as possible. Next, specifically determine the arguments for the first planned function call.
Finally, based on this consideration, create the JSON for the first planned function call in a code block.
Your response must include both the plan (in Japanese) and the JSON for the first function call.
Use the following response format: {"name": function_name, "parameters": dictionary_of_argument_names_and_values}
Do not use variables."""

# Text appended to every tool result (prompt-based format)
FOLLOW_UP = "Revise the plan or the tools to use only if necessary. Then proceed according to the plan."

# Sample scenario: candidate search returns two bridges, the damage record narrows
# them down, and the damaged range defines the water-stagnation area.
# The bridge is fictitious.
SAMPLE_QUESTION = ("Run a fatigue analysis of Sample Bridge in Tokyo. "
                   "Set the range that is actually damaged as the water-stagnation area in the analysis.")

# ---------------------------------------------------------------------------
# Tool schemas (Table 2). 
# ---------------------------------------------------------------------------
TOOLS = [
  {
    "type": "function",
    "function": {
      "name": "fetch_bridge_ids_from_db",
      "description": "Retrieves a list of bridge IDs from the database using information such as the bridge name and location. Specify as many arguments as possible so that the retrieved results can identify a single bridge.",
      "parameters": {
        "type": "object",
        "properties": {
          "bridge_name": {"type": "string", "description": "Bridge name. The search uses partial matching. Example: 'Aoyama Viaduct'."},
          "route_code": {"type": "string", "description": "Four-digit route number. Example: '0007'."},
          "area_value": {"type": "string", "description": "Name of the Regional Development Bureau. Specify one of the following: Hokkaido Development Bureau, Tohoku, Kanto, ..., Okinawa. Example: 'Kanto'."},
          "office_value": {"type": "string", "description": "Name of the office. For the Hokkaido Development Bureau, use a Development and Construction Department name; for other Regional Development Bureaus, use a River and National Highway Office or National Highway Office name."},
          "sub_office_value": {"type": "string", "description": "Name of the branch office. Example: 'National Highway Maintenance Branch Office'."},
          "start_addr": {"type": "string", "description": "Address on the starting-point side of the bridge. Example: 'XX City, YY Prefecture'."}
        },
        "required": []
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "fetch_bridge_damage_with_ids",
      "description": "Retrieves the most severe damage recorded for a specified major bridge component, such as the deck slab or main girder, using bridge IDs. This function can be used to filter bridges with damage.",
      "parameters": {
        "type": "object",
        "properties": {
          "bridge_id": {"type": "array", "items": {"type": "string"}, "description": "List of bridge IDs. Example: ['40.51432,141.29849']."},
          "par_material_value": {"type": "string", "description": "Major bridge component. Specify one of the following: main girder, cross girder, deck slab, column/wall, or other pier components."}
        },
        "required": ["bridge_id", "par_material_value"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "fetch_bridge_info_with_id",
      "description": "Retrieves basic bridge information using a bridge ID, including traffic volume, a list of roadway widths, web height, bridge length, the image filename of the cross-sectional drawing, wing widths, and the number of deck slabs.",
      "parameters": {
        "type": "object",
        "properties": {
          "bridge_id": {"type": "string", "description": "Bridge ID. Example: '40.51432,141.29849'."}
        },
        "required": ["bridge_id"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "read_bridge_cross_section",
      "description": "Reads the distances between girders (deck slab widths) from a bridge cross-sectional drawing.",
      "parameters": {
        "type": "object",
        "properties": {
          "cross_section_file_name": {"type": "string", "description": "Image filename of the cross-sectional drawing. Example: '40.51432,141.29849.png'."}
        },
        "required": ["cross_section_file_name"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "calculate_real_load_positions",
      "description": "Estimates the actual wheel-load positions from information such as roadway widths.",
      "parameters": {
        "type": "object",
        "properties": {
          "road_info": {"type": "array", "items": {"type": "number"}, "description": "List of roadway-width information containing 16 values, such as total width, curb width, shoulder width, and roadway width, in metres."},
          "girder_distances": {"type": "array", "items": {"type": "number"}, "description": "List of distances between girders in millimetres. Girder spacing is typically in the range of 2000 to 4000 mm."},
          "wing_widths": {"type": "array", "items": {"type": "number"}, "description": "Two-element list of wing widths in metres. Wing widths are typically in the range of 0.5 to 2.0 m."}
        },
        "required": ["road_info", "girder_distances", "wing_widths"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "calculate_load_node_position",
      "description": "Generates node positions in the x direction from information such as girder spacing and haunch height, and returns the node positions closest to the actual load positions required for numerical analysis.",
      "parameters": {
        "type": "object",
        "properties": {
          "girder_distances": {"type": "array", "items": {"type": "number"}, "description": "List of distances between girders in millimetres."},
          "n_girders": {"type": "integer", "description": "Number of main girders."},
          "load_position": {"type": "array", "items": {"type": "number"}, "description": "Actual load positions."},
          "upper_flange_width": {"type": "number", "description": "Upper flange width in metres. If unknown, temporarily use 0.25 m for a composite plate-girder bridge and 0.4 m for a non-composite plate-girder bridge."},
          "hanch_height": {"type": "number", "description": "Haunch height in metres. If unknown, use 0.08 m."}
        },
        "required": ["girder_distances", "n_girders", "load_position", "upper_flange_width", "hanch_height"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "run_fatigue_analysis",
      "description": "Runs the fatigue analysis. The x direction is the transverse direction of the bridge axis, corresponding to the width direction of the bridge or deck slab, and the y direction is the longitudinal direction along the bridge axis, corresponding to the length direction of the bridge or deck slab.",
      "parameters": {
        "type": "object",
        "properties": {
          "project_name": {"type": "string", "description": "Project name. Example: 'test_project'."},
          "bridge_name": {"type": "string", "description": "Bridge name. Example: 'Tatsumi Bridge'."},
          "constructed_year": {"type": "integer", "description": "Year of construction. Example: 2000."},
          "n_girders": {"type": "integer", "description": "Number of main girders."},
          "n_decks": {"type": "integer", "description": "Number of deck slabs in the longitudinal bridge direction."},
          "span_lengths": {"type": "number", "description": "Analytical span length of the bridge (m). To align with a mesh size of 20 cm in the bridge-axis direction, the span length is chosen as the value among multiples of (number of deck slabs, n_decks × 2 × 0.2 m) that is closest to the actual bridge length (span length)."},
          "girder_distances": {"type": "array", "items": {"type": "number"}, "description": "List of distances between girders (deck slab widths), in metres. Example: [2.8, 2.8, 2.8]."},
          "web_heights": {"type": "number", "description": "Web height in metres. Example: 1.5."},
          "slab_thickness": {"type": "number", "description": "Deck slab thickness in metres, typically in the range of approximately 0.2 to 0.3 m. Example: 0.23."},
          "upper_flange_width": {"type": "number", "description": "Upper flange width in metres. If unknown, temporarily use 0.25 m for a composite plate-girder bridge and 0.4 m for a non-composite plate-girder bridge. Example: 0.3."},
          "lower_flange_width": {"type": "number", "description": "Lower flange width in metres. If unknown, temporarily use the upper flange width plus 0.1 m. Example: 0.5."},
          "flange_thickness": {"type": "number", "description": "Flange thickness in metres. If unknown, temporarily use 0.022 m. Example: 0.022."},
          "web_thickness": {"type": "number", "description": "Web thickness in metres. If unknown, temporarily use 0.01 m. Example: 0.01."},
          "load_position_x": {"type": "array", "items": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}, "description": "List of x coordinates, in metres, of the wheel-load positions used in the fatigue analysis. Use the output of calculate_load_node_position."},
          "total_loads": {"type": "integer", "description": "The estimated number of 10-ton load applications from the year of construction up to 2025. It is approximated by the following expression:('Number of small vehicles' ×0.004+'Number of large vehicles' ×0.234)×0.5×1.5×365×(2025−'Year of construction'). Example: 5000000."},
          "corrosion_gel": {"type": "number", "description": "Amount of corrosion gel in g/cm2. Use 0 if corrosion is not considered. Example: 0.0."},
          "water_stag_area": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Area of stagnant water (m). Format: [[x_start, x_end], [y_start, y_end]]. If ponding conditions are unknown, for deck slabs in the Kanto region, the x-direction is tentatively taken as the range of the leftmost slab (refer to girder_distances), and the y-direction is tentatively considered from 40 cm to half the span length."},
          "records_xs": {"type": "number", "description": "x coordinate, in metres, at which the deck slab displacement history is recorded. Because the displacement should be recorded at a wheel-load position used in the analysis, select a value that appears multiple times in load_position_x and corresponds to the deck slab location whose damage history is of greatest interest."}
        }
      }
    }
  }
]

# Field names with units (Appendix D).  tool name -> {plain name: name with unit}
UNIT_FIELD_NAMES = {
    "calculate_real_load_positions": {
        "road_info": "road_info_m", "girder_distances": "girder_distances_mm", "wing_widths": "wing_widths_m"},
    "calculate_load_node_position": {
        "girder_distances": "girder_distances_mm", "load_position": "load_position_m",
        "upper_flange_width": "upper_flange_width_m", "hanch_height": "hanch_height_m"},
    "run_fatigue_analysis": {
        "span_lengths": "span_lengths_m", "girder_distances": "girder_distances_m", "web_heights": "web_heights_m",
        "slab_thickness": "slab_thickness_m", "upper_flange_width": "upper_flange_width_m",
        "lower_flange_width": "lower_flange_width_m", "flange_thickness": "flange_thickness_m",
        "web_thickness": "web_thickness_m", "load_position_x": "load_position_x_m",
        "corrosion_gel": "corrosion_gel_g_per_cm2", "water_stag_area": "water_stag_area_m",
        "records_xs": "records_xs_m"},
}


def tool_schemas(units=False):
    """Return the seven schemas, with plain field names or with field names that include units.
    In the unit version, references to a renamed field inside the same tool's descriptions are renamed too."""
    tools = copy.deepcopy(TOOLS)
    if not units:
        return tools
    for t in tools:
        f = t["function"]
        names = UNIT_FIELD_NAMES.get(f["name"], {})
        if not names:
            continue
        p = f["parameters"]

        def rename(text):
            for old, new in names.items():
                text = re.sub(r"\b%s\b" % re.escape(old), new, text)
            return text
        p["properties"] = {names.get(k, k): {**v, "description": rename(v["description"])}
                           for k, v in p["properties"].items()}
        if "required" in p:
            p["required"] = [names.get(k, k) for k in p["required"]]
    return tools


def to_plain_names(tool, args):
    """Map field names with units back to the plain names used by the tool implementations."""
    rev = {v: k for k, v in UNIT_FIELD_NAMES.get(tool, {}).items()}
    return {rev.get(k, k): v for k, v in args.items()}


# ---------------------------------------------------------------------------
# Demo tools (fictitious sample values, same input/output format as Table 2)
# ---------------------------------------------------------------------------
SAMPLE_BRIDGES = {          # two candidates returned for "Sample Bridge"
    "SB-0001": {"name": "Sample Bridge (north side)"},
    "SB-0002": {"name": "Sample Bridge (south side)"},
}
SAMPLE_DAMAGE = {           # deck-slab inspection records (only SB-0002 is damaged)
    "SB-0002": {"material": "concrete", "soundness": "II",
                "damage": "deck cracking in slabs 1 to 3 from the left, out of 3 slabs in the transverse direction"},
}
SAMPLE_INFO = {
    "SB-0001": {"constructed_year": 1992, "n_girders": 4, "n_decks": 5, "bridge_type": "non-composite plate girder",
                "web_height": 1.4, "slab_thickness": 0.24, "cross_section_image_file": "SB-0001.png",
                "traffic_volume": 18000, "large_vehicle_ratio": "25%", "bridge_length": 22.0,
                "road_info": [9.5, 8.5, 0.5, 0.3, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    "SB-0002": {"constructed_year": 1985, "n_girders": 4, "n_decks": 5, "bridge_type": "non-composite plate girder",
                "web_height": 1.5, "slab_thickness": 0.22, "cross_section_image_file": "SB-0002.png",
                "traffic_volume": 20000, "large_vehicle_ratio": "30%", "bridge_length": 24.7,
                "road_info": [9.6, 8.6, 0.5, 0.3, 0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
}
SAMPLE_CROSS_SECTION = {"girder_distances": [2500, 2500, 2500], "wing_widths": [0.9, 0.9]}   # mm, m
SAMPLE_REAL_LOAD_POSITIONS = [1.3, 3.1]
SAMPLE_LOAD_NODES = {"load_node_positions": [[[0.75, 1.25], [2.55, 3.05]], [[1.25, 1.75], [3.05, 3.55]]],
                     "record_xs_candidates": [1.25, 3.05]}


def fetch_bridge_ids_from_db(bridge_name="", **kwargs):
    name = re.sub(r"\(.*?\)", "", str(bridge_name or "")).strip().lower()
    if name and ("sample bridge" in name or name in "sample bridge"):
        return [{"name": b["name"], "id": i} for i, b in SAMPLE_BRIDGES.items()]
    return []


def fetch_bridge_damage_with_ids(bridge_id=None, par_material_value="", **kwargs):
    ids = bridge_id if isinstance(bridge_id, list) else [bridge_id]
    slab = "slab" in str(par_material_value).lower()
    return {str(i): (SAMPLE_DAMAGE.get(str(i), {}) if slab else {}) for i in ids}


def fetch_bridge_info_with_id(bridge_id=None, **kwargs):
    return SAMPLE_INFO.get(str(bridge_id), {"error": f"no record for bridge ID {bridge_id}"})


def read_bridge_cross_section(cross_section_file_name=None, **kwargs):
    # Return a fixed sample result for demonstration purposes.
    return SAMPLE_CROSS_SECTION


def calculate_real_load_positions(**kwargs):
    return SAMPLE_REAL_LOAD_POSITIONS


def calculate_load_node_position(**kwargs):
    return SAMPLE_LOAD_NODES


def run_fatigue_analysis(_log_dir=".", **params):
    """Does not run an analysis. Checks the received parameter set, saves it and returns a receipt."""
    schema = TOOLS[-1]["function"]["parameters"]["properties"]
    types = {"string": str, "integer": int, "number": (int, float), "array": list}
    missing = [k for k in schema if k not in params]
    bad_type = [k for k, s in schema.items() if k in params and not isinstance(params[k], types[s["type"]])]
    path = os.path.join(_log_dir, "run_fatigue_analysis_params.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)
    return {"status": "received", "missing_parameters": missing, "type_errors": bad_type, "saved_to": path}


TOOL_FUNCTIONS = {f.__name__: f for f in [
    fetch_bridge_ids_from_db, fetch_bridge_damage_with_ids, fetch_bridge_info_with_id,
    read_bridge_cross_section, calculate_real_load_positions, calculate_load_node_position, run_fatigue_analysis]}


# ---------------------------------------------------------------------------
# Argument checks (warning type, Section 4.5): the call is never rejected
# ---------------------------------------------------------------------------
def _numbers(v):
    if isinstance(v, list):
        for x in v:
            yield from _numbers(x)
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        yield v


def check_arguments(tool, args):
    """args use plain field names. Returns a list of warning messages."""
    warnings = []
    if tool in ("calculate_real_load_positions", "calculate_load_node_position"):
        g = args.get("girder_distances")
        if isinstance(g, list) and any(x < 100 for x in _numbers(g)):
            warnings.append(f"girder_distances={g} does not look like millimetres (this argument expects mm).")
    if tool == "run_fatigue_analysis":
        span, n = args.get("span_lengths"), args.get("n_decks")
        if isinstance(span, (int, float)) and isinstance(n, int) and n > 0:
            unit = n * 2 * 0.2
            if abs(span / unit - round(span / unit)) > 1e-6:
                warnings.append(f"span_lengths={span} is not a multiple of n_decks x 2 x 0.2 = {unit:.2f} m.")
    return warnings


def call_tool(name, args, check, log_dir):
    """Run a demo tool and return (text returned to the model, warnings)."""
    if name not in TOOL_FUNCTIONS:
        return json.dumps({"error": f"unknown function {name}"}), []
    args = to_plain_names(name, args)
    warnings = check_arguments(name, args) if check else []
    extra = {"_log_dir": log_dir} if name == "run_fatigue_analysis" else {}
    result = TOOL_FUNCTIONS[name](**args, **extra)
    text = json.dumps(result, ensure_ascii=False)
    if warnings:
        text = "Argument check warnings (the call was executed):\n" + "\n".join("- " + w for w in warnings) + "\n" + text
    return text, warnings


# ---------------------------------------------------------------------------
# Parsing of model outputs
# ---------------------------------------------------------------------------
def extract_tool_call(text):
    """First JSON object of the form {"name": ..., "parameters": {...}} in the reply (prompt-based format)."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "name" in obj:
            params = obj.get("parameters", obj.get("arguments", {}))
            return obj["name"], params if isinstance(params, dict) else {}
    return None, None


def split_channels(raw):
    """Split a gpt-oss reply into (reasoning, final answer). Other models: ("", raw)."""
    marker = "<|channel|>final<|message|>"
    if marker in raw:
        reasoning, final = raw.split(marker, 1)
        reasoning = reasoning.replace("<|channel|>analysis<|message|>", "")
        reasoning = re.sub(r"<\|end\|>\s*<\|start\|>assistant\s*$", "", reasoning.strip())
    else:
        reasoning, final = "", raw
    for tok in ("<|return|>", "<|end|>", "<|eot_id|>", "<end_of_turn>"):
        final = final.replace(tok, "")
    return reasoning.strip(), final.strip()


def parse_harmony_output(raw):
    """Split generated harmony text into messages {channel, recipient, content_type, text}."""
    segs = []
    for part in re.split(r"<\|start\|>", raw):
        if "<|message|>" not in part:
            continue
        header, text = part.split("<|message|>", 1)
        for tok in ("<|end|>", "<|call|>", "<|return|>"):
            text = text.split(tok)[0]
        ch = re.search(r"<\|channel\|>\s*(\w+)", header)
        rc = re.search(r"to=([\w.\-]+)", header)
        ct = re.search(r"<\|constrain\|>\s*(\w+)", header)
        segs.append({"channel": ch.group(1) if ch else None, "recipient": rc.group(1) if rc else None,
                     "content_type": ct.group(1) if ct else None, "text": text.strip()})
    return segs


# ---------------------------------------------------------------------------
# Harmony conversation (gpt-oss only)
# ---------------------------------------------------------------------------
class HarmonyChat:
    def __init__(self, question, units, reasoning):
        import openai_harmony as H
        self.H = H
        self.enc = H.load_harmony_encoding(H.HarmonyEncodingName.HARMONY_GPT_OSS)
        tools = [H.ToolDescription.new(t["function"]["name"], t["function"]["description"],
                                       parameters=t["function"]["parameters"]) for t in tool_schemas(units)]
        functions = H.ToolNamespaceConfig(name="functions", description=None, tools=tools)
        effort = {"low": H.ReasoningEffort.LOW, "medium": H.ReasoningEffort.MEDIUM,
                  "high": H.ReasoningEffort.HIGH}[reasoning]
        self.messages = [
            H.Message.from_role_and_content(
                H.Role.SYSTEM, H.SystemContent.new().with_reasoning_effort(effort).with_tools(functions)),
            H.Message.from_role_and_content(
                H.Role.DEVELOPER, H.DeveloperContent.new().with_instructions(SYSTEM_PROMPT).with_tools(functions)),
            H.Message.from_role_and_content(H.Role.USER, question),
        ]

    def prompt_ids(self):
        convo = self.H.Conversation.from_messages(self.messages)
        return self.enc.render_conversation_for_completion(convo, self.H.Role.ASSISTANT)

    def stop_tokens(self):
        return self.enc.stop_tokens_for_assistant_actions()

    def add_assistant(self, seg):
        H = self.H
        msg = H.Message.from_role_and_content(H.Role.ASSISTANT, seg["text"]).with_channel(seg["channel"] or "analysis")
        if seg["recipient"]:
            msg = msg.with_recipient(seg["recipient"])
            if seg["content_type"]:
                msg = msg.with_content_type("<|constrain|>" + seg["content_type"])
        self.messages.append(msg)

    def add_tool_result(self, recipient, text):
        H = self.H
        self.messages.append(H.Message.from_author_and_content(H.Author.new(H.Role.TOOL, recipient), text)
                             .with_channel("commentary"))


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------
def build_user_prompt(question, units):
    return (USER_PROMPT_INTRO + "\n" + json.dumps(tool_schemas(units), ensure_ascii=False, indent=2)
            + "\n\n\nQuestion:\n" + question + "\n")


def run(model_key="gpt-oss-120b", fmt="prompt", reasoning="high", units=False, check=False,
        question=SAMPLE_QUESTION, max_turns=MAX_TURNS, max_tokens=MAX_TOKENS, log_root="logs"):
    from mlx_lm import load, generate

    is_gpt_oss = model_key.startswith("gpt-oss")
    if fmt == "harmony" and not is_gpt_oss:
        raise ValueError("the harmony format is only available for gpt-oss")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(log_root, f"{stamp}_{model_key}_{fmt}" + (f"_{reasoning}" if is_gpt_oss else "")
                           + f"_units-{'on' if units else 'off'}_check-{'on' if check else 'off'}")
    os.makedirs(log_dir, exist_ok=True)
    settings = {"model": MODELS[model_key], "format": fmt, "reasoning": reasoning if is_gpt_oss else None,
                "units": units, "check": check, "temperature": TEMPERATURE, "max_turns": max_turns,
                "max_tokens": max_tokens, "question": question}
    with open(os.path.join(log_dir, "settings.json"), "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)
    log_f = open(os.path.join(log_dir, "turns.jsonl"), "w", encoding="utf-8")

    model, tokenizer = load(MODELS[model_key])
    # temperature 0: mlx_lm.generate uses greedy (argmax) decoding when no sampler is given
    gen_kwargs = {"max_tokens": max_tokens}

    if fmt == "harmony":
        chat = HarmonyChat(question, units, reasoning)
        for token_id in chat.stop_tokens():     # stop at a tool call (<|call|>) or at the end of the answer
            tokenizer.add_eos_token(token_id)
    else:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(question, units)}]
        template_kwargs = {"reasoning_effort": reasoning} if is_gpt_oss else {}

    status, t_start = "max turns reached", time.time()
    for turn in range(1, max_turns + 1):
        t0 = time.time()
        if fmt == "harmony":
            prompt = chat.prompt_ids()
        else:
            prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **template_kwargs)
        raw = generate(model, tokenizer, prompt=prompt, **gen_kwargs)
        rec = {"turn": turn, "generation_sec": round(time.time() - t0, 2), "raw_output": raw}

        if fmt == "harmony":
            segs = parse_harmony_output(raw)
            call = next((s for s in segs if (s["recipient"] or "").startswith("functions.")), None)
            rec["reasoning"] = "\n".join(s["text"] for s in segs if s is not call and s["channel"] != "final")
            rec["final"] = next((s["text"] for s in segs if s["channel"] == "final"), None)
            for s in segs:
                if s["channel"] != "final":
                    chat.add_assistant(s)          # reasoning is kept in the history
            name = call["recipient"].split(".", 1)[1] if call else None
            if call:
                try:
                    args = json.loads(call["text"])
                except json.JSONDecodeError as e:
                    args, result, warnings = None, f"Error while parsing the function arguments: {e}", []
        else:
            rec["reasoning"], rec["final"] = split_channels(raw)
            messages.append({"role": "assistant", "content": rec["final"]})   # past reasoning is not kept
            name, args = extract_tool_call(rec["final"])

        if name is None:                            # no tool call = final answer
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            status = "answered"
            break
        if args is not None:
            result, warnings = call_tool(name, args, check, log_dir)
        rec.update({"tool": name, "arguments": args, "tool_result": result, "check_warnings": warnings})
        if fmt == "harmony":
            chat.add_tool_result(call["recipient"], result)
        else:
            messages.append({"role": "user", "content": "Tool results: " + result + "\n" + FOLLOW_UP})
        rec["turn_sec"] = round(time.time() - t0, 2)
        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()
        print(f"[turn {turn}] {name}({json.dumps(args, ensure_ascii=False)[:120]}) -> {result[:120]}")

    summary = {"status": status, "turns": turn, "total_sec": round(time.time() - t_start, 1)}
    log_f.write(json.dumps({"summary": summary}, ensure_ascii=False) + "\n")
    log_f.close()
    print(f"{status} after {turn} turns ({summary['total_sec']} s). Logs: {log_dir}")
    return log_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(MODELS), default="gpt-oss-120b")
    ap.add_argument("--format", choices=["prompt", "harmony"], default="prompt")
    ap.add_argument("--reasoning", choices=["high", "medium", "low"], default="high",
                    help="reasoning effort of gpt-oss-120b (ignored for Gemma)")
    ap.add_argument("--units", action="store_true", help="use field names with units (Appendix D)")
    ap.add_argument("--check", action="store_true", help="enable the warning-type argument checks (Section 4.5)")
    ap.add_argument("--question", default=SAMPLE_QUESTION)
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--dump-schemas", metavar="DIR", help="write both schema versions as JSON files and exit")
    a = ap.parse_args()
    if a.dump_schemas:
        os.makedirs(a.dump_schemas, exist_ok=True)
        for units, fn in [(False, "tools_schema.json"), (True, "tools_schema_with_units.json")]:
            with open(os.path.join(a.dump_schemas, fn), "w", encoding="utf-8") as f:
                json.dump(tool_schemas(units), f, ensure_ascii=False, indent=2)
        return
    run(a.model, a.format, a.reasoning, a.units, a.check, a.question, a.max_turns, a.max_tokens, a.log_dir)


if __name__ == "__main__":
    main()
