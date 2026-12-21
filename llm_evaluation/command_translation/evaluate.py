from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import warnings
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, pstdev, stdev
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = json.loads((HERE / "model_config.json").read_bytes())
STRATEGIES = {"zero_shot": "zero_shot", "icl": "few_shot",
              "cot": "cot", "cot_icl": "cot_few_shot"}
TOKENIZER = LLAMA_MODEL = None


def inputs():
    items = json.loads((ROOT / "benchmarks/command_translation/command_translation.json").read_bytes())
    if len(items) != 200 or len({q["test_id"] for q in items}) != 200:
        raise ValueError("Expected 200 unique IDs")
    for item in items:
        if not all(item[field].strip() for field in ("user_request", "expected_command", "category")):
            raise ValueError("Missing benchmark field")
    folder = ROOT / "prompts/command_translation"
    prompts = {k: json.loads((folder / (k + ".json")).read_bytes()) for k in STRATEGIES}
    demos = prompts["icl"]["demonstrations"]
    if len(demos) != 69 or prompts["cot_icl"]["demonstrations_from"] != "icl.json":
        raise ValueError("Check the demonstration pool")
    examples = format_icl_examples(demos)
    return items, {k: [v["user_template"].format(user_request=q["user_request"], examples=examples)
                       for q in items] for k, v in prompts.items()}, prompts


def format_icl_examples(demos) -> str:
    blocks = []
    for i, demo in enumerate(demos, start=1):
        demo_id = demo.get('demo_id', f'ICL{i:03d}')
        category = demo.get('category', 'Unknown')
        blocks.append(f'''{i}. Demo ID: {demo_id} | Category: {category}\nUser Request: "{demo['user_request']}"\nPowerMill Command: {demo['expected_command']}''')
    return '\n\n'.join(blocks)


def extract_command(response_text: str) -> str:
    """
        Preserve compound/multi-command responses while removing wrappers.
        """
    text = str(response_text).strip()
    text = re.sub('^```[A-Za-z0-9_-]*\\s*', '', text)
    text = re.sub('\\s*```$', '', text)
    text = text.strip()
    markers = ['PowerMILL Command:', 'PowerMill Command:', 'POWERMILL COMMAND:', 'Command:', 'COMMAND:', 'Answer:', 'A:', '→']
    for marker in markers:
        if marker in text:
            text = text.split(marker, 1)[-1].strip()
            break
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    text = ' '.join(lines)
    if len(text) >= 2 and text[0] == text[-1] and (text[0] in {'"', "'"}):
        text = text[1:-1].strip()
    return text


def normalize_command(command: str) -> str:
    """
    Normalize only non-semantic formatting differences.

    Tolerated:
    - case
    - extra whitespace
    - spaces around semicolons
    - optional final semicolon

    Not tolerated:
    - different command keywords
    - different property names
    - different values
    - reordered command sequence
    """
    if command is None:
        return ''
    text = str(command).strip().upper()
    text = re.sub('\\s+', ' ', text)
    text = re.sub('\\s*;\\s*', ';', text)
    text = text.rstrip(';').strip()
    return text


def raw_exact_match(expected: str, predicted: str) -> bool:
    """
    Secondary diagnostic metric only.
    Case-insensitive raw string equality after outer strip.
    """
    return str(expected).strip().upper() == str(predicted).strip().upper()


def sequence_similarity(expected: str, predicted: str) -> float:
    """
    Diagnostic-only string similarity after normalization.
    Not used to define Success.
    """
    e = normalize_command(expected)
    p = normalize_command(predicted)
    return SequenceMatcher(None, e, p).ratio()


def parse_expected_structure(command: str) -> Dict[str, Any]:
    """
    Lightweight diagnostic parser.
    It does NOT define correctness; Success is normalized exact agreement.

    The parser exposes the first command segment and quoted values to help
    inspect failures by action/object/property/value.
    """
    norm = normalize_command(command)
    segments = [x.strip() for x in norm.split(';') if x.strip()]
    first = segments[0] if segments else ''
    first_tokens = first.split()
    action = first_tokens[0] if len(first_tokens) >= 1 else ''
    object_name = first_tokens[1] if len(first_tokens) >= 2 else ''
    second_segment = segments[1] if len(segments) >= 2 else ''
    second_tokens = second_segment.split()
    property_name = second_tokens[0] if second_tokens else ''
    quoted_values = re.findall('["\']([^"\']+)["\']', norm)
    return {'normalized': norm, 'segments': segments, 'action': action, 'object': object_name, 'property': property_name, 'quoted_values': quoted_values}


def evaluate_prediction(expected: str, predicted: str) -> Dict[str, Any]:
    expected_norm = normalize_command(expected)
    predicted_norm = normalize_command(predicted)
    success = expected_norm == predicted_norm
    exact = raw_exact_match(expected, predicted)
    similarity = sequence_similarity(expected, predicted)
    expected_struct = parse_expected_structure(expected)
    predicted_struct = parse_expected_structure(predicted)
    failed = predicted.strip().upper() in {'', 'ERROR', 'UNKNOWN'}
    return {'success': success, 'raw_exact_match': exact, 'sequence_similarity': similarity, 'failed': failed, 'expected_normalized': expected_norm, 'predicted_normalized': predicted_norm, 'expected_action': expected_struct['action'], 'predicted_action': predicted_struct['action'], 'expected_object': expected_struct['object'], 'predicted_object': predicted_struct['object'], 'expected_property': expected_struct['property'], 'predicted_property': predicted_struct['property'], 'expected_values': expected_struct['quoted_values'], 'predicted_values': predicted_struct['quoted_values']}


def load_llama_model():
    global TOKENIZER, LLAMA_MODEL
    if TOKENIZER is not None and LLAMA_MODEL is not None:
        print('Llama model already loaded in this process.')
        return (TOKENIZER, LLAMA_MODEL)
    if not Path(MODEL_PATH).exists():
        raise RuntimeError(f'Local Llama model path does not exist: {MODEL_PATH}')
    print('Loading local Llama 3.1 70B in 4-bit NF4...')
    
    q = BitsAndBytesConfig(load_in_4bit=OPTIONS['load_in_4bit'], bnb_4bit_quant_type=OPTIONS['quantization'], bnb_4bit_compute_dtype=getattr(torch, OPTIONS['compute_dtype']), bnb_4bit_use_double_quant=OPTIONS['double_quant'])
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(MODEL_PATH, quantization_config=q, device_map='auto', max_memory={0: '44GiB', 1: '44GiB', 'cpu': '100GiB'}, torch_dtype=getattr(torch, OPTIONS['compute_dtype']), low_cpu_mem_usage=True, local_files_only=True)
    mdl.eval()
    TOKENIZER, LLAMA_MODEL = (tok, mdl)
    print('Llama model loaded.')
    return (TOKENIZER, LLAMA_MODEL)


def llama_input_device():
    try:
        d = LLAMA_MODEL.get_input_embeddings().weight.device
        if str(d) != 'meta':
            return d
    except Exception:
        pass
    for p in LLAMA_MODEL.parameters():
        if str(p.device) != 'meta':
            return p.device
    raise RuntimeError('Could not determine a valid Llama input device.')


def local_llama_generate(prompt: str, max_new_tokens: int) -> Dict[str, Any]:
    if TOKENIZER is None or LLAMA_MODEL is None:
        raise RuntimeError('Llama model/tokenizer are not loaded.')
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}]
    enc = TOKENIZER.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt', return_dict=True)
    dev = llama_input_device()
    input_ids = enc['input_ids'].to(dev)
    attention_mask = enc['attention_mask'].to(dev) if 'attention_mask' in enc else torch.ones_like(input_ids)
    input_tokens = int(input_ids.shape[-1])
    t0 = time.perf_counter()
    with torch.inference_mode():
        out_ids = LLAMA_MODEL.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=max_new_tokens, do_sample=OPTIONS['do_sample'], use_cache=True, pad_token_id=TOKENIZER.pad_token_id, eos_token_id=TOKENIZER.eos_token_id)
    latency = time.perf_counter() - t0
    gen_ids = out_ids[0, input_tokens:]
    raw = TOKENIZER.decode(gen_ids, skip_special_tokens=True).strip()
    return {'raw_response': raw, 'latency': latency, 'input_tokens': input_tokens, 'output_tokens': int(gen_ids.shape[-1]), 'total_tokens': input_tokens + int(gen_ids.shape[-1])}



def provider(key, options):
    global MODEL_PATH, OPTIONS, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, torch
    model = options["model"]
    temp = options["temperature"]
    if options["adapter_source"] == "reconstructed":
        warnings.warn("Reconstructed adapter and shared prompt. Historical API details are unverified.")
    if key == "gpt4o":
        from langchain_openai import ChatOpenAI
        client = ChatOpenAI(model=model, temperature=temp)
        return lambda prompt: client.invoke(prompt).content.strip()
    if key == "claude_sonnet45":
        from anthropic import Anthropic
        client = Anthropic()

        def claude(prompt):
            response = client.messages.create(model=model, temperature=temp,
                max_tokens=options["max_tokens"], messages=[{"role": "user", "content": prompt}])
            return "\n".join(x.text for x in response.content if getattr(x, "text", None)).strip()
        return claude
    if key == "gpt5":
        from openai import OpenAI
        client = OpenAI()
        return lambda prompt: client.responses.create(model=model, input=prompt).output_text.strip()
    if key == "gemini37_flash":
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        settings = types.GenerateContentConfig(temperature=temp,
            thinking_config=types.ThinkingConfig(thinking_level=options["thinking_level"].upper()))
        return lambda prompt: client.models.generate_content(
            model=model, contents=prompt, config=settings).text.strip()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    MODEL_PATH = os.environ["LLAMA_MODEL_PATH"]
    OPTIONS = options
    load_llama_model()
    return lambda prompt: local_llama_generate(prompt, options["max_new_tokens"])["raw_response"]


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            yield from csv.DictReader(stream)
        elif path.suffix.lower() == ".json":
            yield from json.load(stream)
        else:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def score(row, item):
    for field in ("user_request", "expected_command", "category", "difficulty"):
        if field in row and row[field] != item[field]:
            raise ValueError(f"Benchmark mismatch at {item['test_id']} ({field})")
    error = row.get("api_error") or row.get("inference_error")
    predicted = "ERROR" if error else extract_command(row["raw_response"])
    return dict(predicted_command=predicted,
                **evaluate_prediction(item["expected_command"], predicted))


def summarize(rows, items, options, selected):
    benchmark = {str(q["test_id"]): q for q in items}
    passes = range(1, options["passes"] + 1)
    scores = {s: {i: {} for i in passes} for s in selected}
    aliases = {v: k for k, v in STRATEGIES.items()}
    for row in rows:
        strategy = aliases.get(row["strategy"], row["strategy"])
        if strategy not in STRATEGIES:
            raise ValueError("Unknown strategy")
        if strategy not in selected:
            continue
        if row["model"] != options["model"]:
            raise ValueError("Wrong model")
        group = scores[strategy][int(row["pass"])]
        uid = str(row["test_id"])
        if uid in group:
            raise ValueError("Duplicate response")
        group[uid] = score(row, benchmark[uid])
    results = {}
    for strategy, groups in scores.items():
        if any(set(g) != set(benchmark) for g in groups.values()):
            raise ValueError("Incomplete pass")
        counts = [sum(x["success"] for x in g.values()) for g in groups.values()]
        rates = [100 * n / len(items) for n in counts]
        results[strategy] = dict(correct=sum(counts), total=len(items)*len(passes),
            correct_per_pass=counts, mean_pct=mean(rates), sample_sd_pp=stdev(rates),
            population_sd_pp=pstdev(rates),
            failed=sum(x["failed"] for g in groups.values() for x in g.values()))
    return results


def generate(args, items, prompts, templates, options, selected):
    global SYSTEM
    invoke = provider(args.model, options)
    with args.output.open("x", encoding="utf8") as stream:
        for strategy in selected:
            SYSTEM = templates[strategy]["system_by_model"].get(args.model)
            for i in range(1, options["passes"] + 1):
                for q, prompt in zip(items, prompts[strategy]):
                    row = dict(q, strategy=STRATEGIES[strategy], model=options["model"])
                    row["pass"] = i
                    try:
                        row["raw_response"] = invoke(prompt)
                    except Exception as exc:
                        row.update(raw_response="", api_error=type(exc).__name__)
                    row.update(score(row, q))
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    yield row


def main():
    parser = argparse.ArgumentParser(description="Score CAM command text without executing commands")
    parser.add_argument("--model", choices=CONFIG, required=True)
    parser.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="all")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true")
    action.add_argument("--offline", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.run != bool(args.output) or (args.output and args.output.exists()):
        parser.error("Use --run with --output and a new file")
    selected = list(STRATEGIES) if args.strategy == "all" else [args.strategy]
    options = CONFIG[args.model]
    items, prompts, templates = inputs()
    if args.offline:
        rows = records(args.offline)
    elif args.run:
        rows = generate(args, items, prompts, templates, options, selected)
    else:
        print(f"Checked {len(items)} requests for {options['model']} and {selected}")
        return
    print(json.dumps(summarize(rows, items, options, selected), indent=2))


if __name__ == "__main__":
    main()
