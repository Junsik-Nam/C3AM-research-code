"""Evaluate four intent prompts. The default action validates local inputs only."""
import argparse
import json
import os
from pathlib import Path
import re
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STRATEGIES = ("zero_shot", "icl", "cot", "cot_icl")
LABELS = ["Feature Recognition", "Toolpath Generation", "PowerMILL Command"]


def read(path):
    return json.loads(path.read_bytes())


def inputs(model):
    config = read(HERE / "model_config.json")[model]
    rows = read(ROOT / "benchmarks/intent_classification/intent_classification.json")
    if len(rows) != 200 or len({x["id"] for x in rows}) != 200:
        raise ValueError("Expected 200 unique request IDs")
    pairs = {}
    for x in rows:
        if x["ground_truth"] not in LABELS:
            raise ValueError(x["id"])
        pairs.setdefault(x["pair_id"], []).append(x)
    if len(pairs) != 100 or any(
        sorted(x["variant"] for x in pair) != ["original", "paraphrase"]
        or len({x["ground_truth"] for x in pair}) != 1 for pair in pairs.values()
    ):
        raise ValueError("Invalid request pairs")
    templates = {}
    for tag in STRATEGIES:
        prompt = read(ROOT / "prompts/intent_classification" / (tag + ".json"))
        variant, = [v for v in prompt["variants"] if config["name"] in v["models"]]
        template = variant["user_prompt"]
        if variant["system_prompt"] is not None or template.count("{question}") != 1:
            raise ValueError(tag)
        templates[tag] = template
    return config, rows, templates


def extract_label(response):
    r = response.upper()
    for c in sorted(LABELS, key=len, reverse=True):
        if c.upper() in r:
            return c
    if 'TOOLPATH GENERATION' in r or 'TOOLPATH' in r:
        return 'Toolpath Generation'
    if 'POWERMILL' in r or 'COMMAND' in r:
        return 'PowerMILL Command'
    if 'FEATURE' in r:
        return 'Feature Recognition'
    return 'UNKNOWN'


def extract_claude_label(response):
    if not isinstance(response, str):
        return 'UNKNOWN'
    m = re.search('FINAL\\s*:\\s*(Feature Recognition|Toolpath Generation|PowerMILL Command)\\s*$', response.strip(), flags=re.IGNORECASE | re.MULTILINE)
    if not m:
        return 'UNKNOWN'
    normalized = m.group(1).lower()
    mapping = {'feature recognition': 'Feature Recognition', 'toolpath generation': 'Toolpath Generation', 'powermill command': 'PowerMILL Command'}
    return mapping[normalized]


def collect_text(msg):
    def _collect_text(obj):
        parts = []
        if obj is None:
            return parts
        if isinstance(obj, str):
            if obj.strip():
                parts.append(obj)
            return parts
        if isinstance(obj, (list, tuple)):
            for x in obj:
                parts.extend(_collect_text(x))
            return parts
        if isinstance(obj, dict):
            for key in ('text', 'content', 'value', 'output_text'):
                if key in obj:
                    parts.extend(_collect_text(obj[key]))
            return parts
        return parts
    content = getattr(msg, 'content', None)
    parts = _collect_text(content)
    if not parts:
        msg_text = getattr(msg, 'text', None)
        if callable(msg_text):
            try:
                msg_text = msg_text()
            except Exception:
                msg_text = None
        parts = _collect_text(msg_text)
    if not parts:
        content_blocks = getattr(msg, 'content_blocks', None)
        parts = _collect_text(content_blocks)
    if parts:
        return '\n'.join((p.strip() for p in parts if p.strip())).strip()
    return str(content).strip()


def prepare_gpt4o(config):
    from langchain_openai import ChatOpenAI

    credential = os.environ[config["key_env"]]
    if not credential.strip():
        raise ValueError("An API credential is required")

    def invoke(prompt):
        llm = ChatOpenAI(model=config["identifier"], api_key=credential,
                            **config["generation"])
        msg = llm.invoke(prompt)
        return collect_text(msg)

    return invoke


def prepare_gpt5(config):
    from langchain_openai import ChatOpenAI

    credential = os.environ[config["key_env"]]
    if not credential.strip():
        raise ValueError("An API credential is required")

    def invoke(prompt):
        llm = ChatOpenAI(model=config["identifier"], api_key=credential,
                            **config["generation"])
        msg = llm.invoke(prompt)
        return msg.content.strip()

    return invoke


def prepare_claude_sonnet45(config):
    from langchain_anthropic import ChatAnthropic

    credential = os.environ[config["key_env"]]
    if not credential.strip():
        raise ValueError("An API credential is required")

    def invoke(prompt):
        llm = ChatAnthropic(model=config["identifier"], api_key=credential,
                            **config["generation"])
        msg = llm.invoke(prompt)
        return msg.content.strip()

    return invoke


def prepare_gemini37_flash(config):
    from langchain_google_genai import ChatGoogleGenerativeAI

    credential = os.environ[config["key_env"]]
    if not credential.strip():
        raise ValueError("An API credential is required")

    def invoke(prompt):
        llm = ChatGoogleGenerativeAI(model=config["identifier"], google_api_key=credential,
                            **config["generation"])
        msg = llm.invoke(prompt)
        return collect_text(msg)

    return invoke


def prepare_llama31_70b(config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    location = os.environ.get("LLAMA_MODEL_PATH") or config["repository"]
    revision = {} if os.environ.get("LLAMA_MODEL_PATH") else {"revision": config["revision"]}
    quant = dict(config["quantization"])
    quant["bnb_4bit_compute_dtype"] = getattr(torch, quant["bnb_4bit_compute_dtype"])
    limits = {int(k) if k.isdigit() else k: v for k, v in config["max_memory"].items()}
    model = AutoModelForCausalLM.from_pretrained(
        location, local_files_only=True, device_map=config["device_map"],
        max_memory=limits, low_cpu_mem_usage=True,
        quantization_config=BitsAndBytesConfig(**quant), **revision
    )
    tokenizer = AutoTokenizer.from_pretrained(
        location, local_files_only=True, clean_up_tokenization_spaces=False, **revision
    )
    generation = {k: tokenizer.eos_token_id if v == "eos" else v
                  for k, v in config["generation"].items()}

    def invoke(prompt):
        messages = [{"role": "user", "content": prompt}]
        tokens = tokenizer.apply_chat_template(
            messages, add_generation_prompt=config["add_generation_prompt"],
            tokenize=True, return_dict=True, return_tensors="pt"
        ).to(model.get_input_embeddings().weight.device)
        with torch.inference_mode():
            response = model.generate(**tokens, **generation)
        return tokenizer.decode(
            response[0][tokens["input_ids"].shape[-1]:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        ).strip()

    return invoke


MODELS = {
    "gpt4o": (prepare_gpt4o, extract_label),
    "gpt5": (prepare_gpt5, extract_label),
    "claude_sonnet45": (prepare_claude_sonnet45, extract_claude_label),
    "gemini37_flash": (prepare_gemini37_flash, extract_label),
    "llama31_70b": (prepare_llama31_70b, extract_label),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS, help="Model key in model_config.json")
    parser.add_argument("--run", action="store_true", help="Enable model inference")
    parser.add_argument("--output", type=Path, help="New JSONL file for predictions")
    args = parser.parse_args()
    config, rows, templates = inputs(args.model)
    prepare, parse_response = MODELS[args.model]
    print(config["name"], len(rows), "questions,", len(templates), "prompts,", config["runs"], "runs")
    if not args.run:
        print("Local checks passed. Inference is disabled.")
        return
    if not args.output or args.output.exists():
        parser.error("Provide a new file with --output")
    invoke = prepare(config)
    with args.output.open("x", encoding="utf8") as output:
        for tag, template in templates.items():
            for run in range(1, config["runs"] + 1):
                correct = 0
                for item in rows:
                    prompt = template.replace("{question}", item["question"])
                    error = None
                    try:
                        label = parse_response(invoke(prompt))
                    except Exception as exc:
                        label = "UNKNOWN"
                        error = type(exc).__name__
                    ok = label == item["ground_truth"]
                    correct += ok
                    record = dict(model=config["name"], prompt=tag, run=run,
                                  id=item["id"], pair_id=item["pair_id"],
                                  prediction=label, correct=ok, error_type=error)
                    print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
                    time.sleep(config["sleep_seconds"])
                print(tag, run, correct, len(rows), f"{correct / len(rows):.1%}")


if __name__ == "__main__":
    main()
