"""C³AM CAM knowledge retrieval. Validation and replay require no network."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIGURATIONS = ("llm_only", "llm_graph", "llm_template_graph")
MODELS = json.loads((HERE / "model_config.json").read_bytes())


def graph_client():
    from SPARQLWrapper import SPARQLWrapper
    graph = SPARQLWrapper(os.environ["GRAPHDB_ENDPOINT"])
    if os.getenv("GRAPHDB_USER"):
        graph.setCredentials(os.environ["GRAPHDB_USER"], os.environ["GRAPHDB_PASSWORD"])
    return graph


def select_query(graph, text):
    # Restrict generated requests to non-federated SELECT queries.
    from rdflib.plugins.sparql.parser import parseQuery
    if parseQuery(text)[1].name != "SelectQuery" or re.search(r"\b(?:SERVICE|FROM)\b", text, re.I):
        raise ValueError("Only local SELECT queries are supported")
    graph.setQuery(text)


def prepare(key, config):
    global client, types, model, tokenizer, torch, JSON, SPARQL_JSON
    if config != "llm_only" or os.environ.get("GRAPHDB_ENDPOINT"):
        from SPARQLWrapper import JSON
        SPARQL_JSON = JSON
        if not os.environ.get("GRAPHDB_ENDPOINT"):
            raise ValueError("Set GRAPHDB_ENDPOINT to a read-only repository endpoint")
    options = MODELS[key]
    if key in ("gpt4o", "gpt5"):
        from openai import OpenAI
        client = OpenAI(api_key=os.environ[options["key_env"]])
    elif key == "claude_sonnet45":
        from anthropic import Anthropic
        client = Anthropic(api_key=os.environ[options["key_env"]])
    elif key == "gemini37_flash":
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=os.environ[options["key_env"]])
    elif key == "llama31_70b":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        path = os.getenv("LLAMA_MODEL_PATH") or options["repository"]
        revision = {} if os.getenv("LLAMA_MODEL_PATH") else {"revision": options["revision"]}
        quant = dict(options["quantization"])
        quant["bnb_4bit_compute_dtype"] = getattr(torch, quant["bnb_4bit_compute_dtype"])
        limits = {int(k) if k.isdigit() else k: v for k, v in options["max_memory"].items()}
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, low_cpu_mem_usage=True, device_map=options["device_map"],
            max_memory=limits, quantization_config=BitsAndBytesConfig(**quant), **revision)
        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, clean_up_tokenization_spaces=False, **revision)


def configure(key, config):
    global CURRENT, MODEL, OPTIONS, PROMPTS, GRAPHDB_SCHEMA, GEOMETRY_TOLERANCE, TEMPERATURE
    global REASONING_EFFORT, STAGE1_MAX_OUTPUT_TOKENS, STAGE3_MAX_OUTPUT_TOKENS
    CURRENT = config
    MODEL = MODELS[key]["identifier"]
    OPTIONS = MODELS[key]["configurations"][config]
    bank = json.loads((ROOT / "prompts/knowledge_retrieval" / (config + ".json")).read_bytes())
    PROMPTS = {name: bank["templates"][ref] for name, ref in bank["by_model"][key].items()}
    GRAPHDB_SCHEMA = PROMPTS.get("schema")
    GEOMETRY_TOLERANCE = OPTIONS.get("geometry_tolerance")
    TEMPERATURE = OPTIONS.get("temperature")
    REASONING_EFFORT = OPTIONS.get("reasoning_effort")
    STAGE1_MAX_OUTPUT_TOKENS = OPTIONS.get("stage1_max_output_tokens")
    STAGE3_MAX_OUTPUT_TOKENS = OPTIONS.get("answer_max_output_tokens")
    return ROUTES[key, config]



def get_ground_truth_from_graphdb(query_info):
    if not os.getenv("GRAPHDB_ENDPOINT"):
        return query_info["ground_truth"][CURRENT]
    sparql = graph_client()
    sparql.setReturnFormat(JSON)
    feature_type = query_info.get('feature_type', '')
    expected = query_info.get('expected', {})
    feature_name = query_info.get('feature_name')
    if feature_name:
        query = PROMPTS['ground_truth_sparql'].format(feature_name=feature_name)
    else:
        return None
    try:
        select_query(sparql, query)
        results = sparql.query().convert()
        operations = []
        for result in results['results']['bindings']:
            operations.append({'feature_name': result.get('featureName', {}).get('value', ''), 'operation_name': result.get('opName', {}).get('value', '') or result.get('resolvedOpName', {}).get('value', ''), 'tool_diameter': float(result['toolDia']['value']), 'feed': float(result['feed']['value']), 'rpm': float(result['rpm']['value']), 'stepover': 0.0, 'stepdown': 0.0})
        return operations
    except Exception as e:
        return None


def zero_scores():
    return {'tolerance_scores': {'total_score': 0.0, 'operation_count_match': 0.0, 'tool_score': 0.0, 'feed_score': 0.0, 'rpm_score': 0.0}, 'categorical_scores': {'total_score': 0.0, 'operation_presence': 0.0, 'tool_appropriateness': 0.0, 'parameter_sanity': 0.0}, 'hallucination': {'has_hallucination': False, 'hallucination_count': 0, 'details': []}}


def run_gpt4o(query_text):
    prompt = PROMPTS['answer_user'].format(query_text=query_text)
    start_time = time.time()
    try:
        response = client.chat.completions.create(model=MODEL, messages=[{'role': 'system', 'content': PROMPTS['answer_system']}, {'role': 'user', 'content': prompt}], max_tokens=OPTIONS['answer_max_tokens'], temperature=TEMPERATURE)
        return {'answer': response.choices[0].message.content, 'latency': time.time() - start_time, 'tokens': response.usage.total_tokens}
    except Exception as e:
        return None


def parse_llm_answer(answer_text):
    operations = []
    pattern = 'Tool\\s*[φ]?\\s*(\\d+\\.?\\d*)\\s*mm.*?Feed\\s*(\\d+\\.?\\d*).*?RPM\\s*(\\d+)'
    matches = re.findall(pattern, answer_text, re.IGNORECASE | re.DOTALL)
    lines = answer_text.split('\n')
    op_names = []
    for line in lines:
        if re.match('^\\d+\\.', line.strip()):
            op_name_match = re.search('^\\d+\\.\\s*([^:]+):', line.strip())
            if op_name_match:
                op_names.append(op_name_match.group(1).strip())
    for i, match in enumerate(matches):
        operations.append({'operation_name': op_names[i] if i < len(op_names) else f'Operation_{i + 1}', 'tool_diameter': float(match[0]), 'feed': float(match[1]), 'rpm': float(match[2]), 'stepover': 0.0, 'stepdown': 0.0})
    return operations


def tolerance_evaluation(pred_ops, gt_ops, tolerance=0.2):
    if len(pred_ops) == 0 or len(gt_ops) == 0:
        return {'total_score': 0.0, 'operation_count_match': 0.0, 'tool_score': 0.0, 'feed_score': 0.0, 'rpm_score': 0.0}
    scores = {}
    scores['operation_count_match'] = 1.0 if len(pred_ops) == len(gt_ops) else min(len(pred_ops), len(gt_ops)) / max(len(pred_ops), len(gt_ops))
    tool_errors = []
    feed_errors = []
    rpm_errors = []
    for pred_op, gt_op in zip(pred_ops, gt_ops):
        tool_error = abs(pred_op['tool_diameter'] - gt_op['tool_diameter']) / gt_op['tool_diameter']
        tool_errors.append(1.0 if tool_error <= 0.1 else max(0, 1 - (tool_error - 0.1) * 5))
        if gt_op['feed'] > 0:
            err = abs(pred_op['feed'] - gt_op['feed']) / gt_op['feed']
            feed_errors.append(1.0 if err <= tolerance else max(0, 1 - (err - tolerance) * 2))
        if gt_op['rpm'] > 0:
            err = abs(pred_op['rpm'] - gt_op['rpm']) / gt_op['rpm']
            rpm_errors.append(1.0 if err <= tolerance else max(0, 1 - (err - tolerance) * 2))
    scores['tool_score'] = sum(tool_errors) / len(tool_errors) if tool_errors else 0
    scores['feed_score'] = sum(feed_errors) / len(feed_errors) if feed_errors else 0
    scores['rpm_score'] = sum(rpm_errors) / len(rpm_errors) if rpm_errors else 0
    scores['total_score'] = scores['operation_count_match'] * 0.2 + scores['tool_score'] * 0.4 + scores['feed_score'] * 0.2 + scores['rpm_score'] * 0.2
    return scores


def categorical_evaluation(pred_ops, gt_ops, query_info):
    if len(pred_ops) == 0:
        return {'total_score': 0.0, 'operation_presence': 0.0, 'tool_appropriateness': 0.0, 'parameter_sanity': 0.0}
    scores = {}
    gt_keywords = set()
    pred_keywords = set()
    for op in gt_ops:
        name = op['operation_name'].lower()
        for k in ['center', 'drill', 'rough', 'finish']:
            if k in name:
                gt_keywords.add(k)
    for op in pred_ops:
        name = op['operation_name'].lower()
        for k in ['center', 'drill', 'rough', 'finish']:
            if k in name:
                pred_keywords.add(k)
    scores['operation_presence'] = len(gt_keywords & pred_keywords) / len(gt_keywords) if gt_keywords else 0.5
    exp = query_info.get('expected', {})
    feature_size = exp.get('diameter', exp.get('sizeX', 100))
    scores['tool_appropriateness'] = sum((1 for op in pred_ops if op['tool_diameter'] <= feature_size * 1.1)) / len(pred_ops)
    feed_ok = sum((1 for op in pred_ops if 10 <= op['feed'] <= 10000))
    rpm_ok = sum((1 for op in pred_ops if 100 <= op['rpm'] <= 30000))
    scores['parameter_sanity'] = (feed_ok + rpm_ok) / (2 * len(pred_ops))
    scores['total_score'] = scores['operation_presence'] * 0.4 + scores['tool_appropriateness'] * 0.3 + scores['parameter_sanity'] * 0.3
    return scores


def check_hallucination(pred_ops, gt_ops):
    hallucinations = []
    for pred_op in pred_ops:
        if pred_op['tool_diameter'] > 100:
            hallucinations.append({'type': 'unrealistic_tool_size', 'value': pred_op['tool_diameter'], 'operation': pred_op['operation_name']})
        if pred_op['feed'] > 10000 or pred_op['feed'] < 1:
            hallucinations.append({'type': 'unrealistic_feed', 'value': pred_op['feed'], 'operation': pred_op['operation_name']})
        if pred_op['rpm'] > 50000 or pred_op['rpm'] < 50:
            hallucinations.append({'type': 'unrealistic_rpm', 'value': pred_op['rpm'], 'operation': pred_op['operation_name']})
    if gt_ops:
        vals = [op['tool_diameter'] for op in gt_ops]
        mn, mx = (min(vals), max(vals))
        for pred_op in pred_ops:
            if pred_op['tool_diameter'] > mx * 3 or pred_op['tool_diameter'] < mn * 0.3:
                hallucinations.append({'type': 'tool_out_of_range', 'value': pred_op['tool_diameter'], 'operation': pred_op['operation_name'], 'expected_range': f'{mn}~{mx}mm'})
    return {'has_hallucination': bool(hallucinations), 'hallucination_count': len(hallucinations), 'details': hallucinations}


def evaluate_query(q):
    meta = {k: q.get(k) for k in ['id', 'base_id', 'feature_name', 'variant', 'difficulty', 'feature_type', 'query']}
    gt = get_ground_truth_from_graphdb(q)
    if not gt:
        return {**meta, 'status': 'gt_failure', 'ground_truth': gt or [], 'prediction': [], 'gpt_answer': '', 'latency': 0.0, 'tokens': 0, **zero_scores()}
    gr = run_gpt4o(q['query'])
    if gr is None:
        return {**meta, 'status': 'api_failure', 'ground_truth': gt, 'prediction': [], 'gpt_answer': '', 'latency': 0.0, 'tokens': 0, **zero_scores()}
    pred = parse_llm_answer(gr['answer'])
    if not pred:
        return {**meta, 'status': 'parse_failure', 'ground_truth': gt, 'prediction': [], 'gpt_answer': gr['answer'], 'latency': gr['latency'], 'tokens': gr['tokens'], **zero_scores()}
    return {**meta, 'status': 'ok', 'ground_truth': gt, 'prediction': pred, 'gpt_answer': gr['answer'], 'latency': gr['latency'], 'tokens': gr['tokens'], 'tolerance_scores': tolerance_evaluation(pred, gt), 'categorical_scores': categorical_evaluation(pred, gt, q), 'hallucination': check_hallucination(pred, gt)}


def get_ground_truth_from_graphdb_gpt4o_llm_graph(query_info):
    if not os.getenv("GRAPHDB_ENDPOINT"):
        return query_info["ground_truth"][CURRENT]
    sparql = graph_client()
    sparql.setReturnFormat(SPARQL_JSON)
    feature_name = query_info.get('feature_name')
    if not feature_name:
        return None
    query = PROMPTS['ground_truth_sparql'].format(feature_name=feature_name)
    try:
        select_query(sparql, query)
        results = sparql.query().convert()
        operations = []
        for result in results['results']['bindings']:
            operations.append({'feature_name': result.get('featureName', {}).get('value', ''), 'operation_name': result.get('opName', {}).get('value', '') or result.get('resolvedOpName', {}).get('value', ''), 'tool_diameter': float(result['toolDia']['value']), 'feed': float(result['feed']['value']), 'rpm': float(result['rpm']['value']), 'stepover': 0.0, 'stepdown': 0.0})
        return operations
    except Exception as e:
        return None


def generate_sparql_with_llm(query_text: str) -> Dict:
    prompt = PROMPTS['stage1_user'].format(query_text=query_text, GRAPHDB_SCHEMA=GRAPHDB_SCHEMA)
    try:
        response = client.chat.completions.create(model=MODEL, messages=[{'role': 'system', 'content': PROMPTS['stage1_system']}, {'role': 'user', 'content': prompt}], temperature=TEMPERATURE, max_tokens=OPTIONS['stage1_max_tokens'])
        answer = response.choices[0].message.content.strip()
        if '```json' in answer:
            answer = answer.split('```json')[1].split('```')[0].strip()
        elif '```' in answer:
            answer = answer.split('```')[1].split('```')[0].strip()
        result = json.loads(answer)
        if not result.get('feature_type') or not result.get('sparql_query'):
            return None
        return result
    except json.JSONDecodeError as e:
        return None
    except Exception as e:
        return None


def execute_sparql(sparql_query: str) -> List[Dict]:
    sparql = graph_client()
    sparql.setReturnFormat(SPARQL_JSON)
    try:
        select_query(sparql, sparql_query)
        results = sparql.query().convert()
        operations = []
        for result in results['results']['bindings']:
            op_type_full = result.get('opType', {}).get('value', '')
            op_type = op_type_full.split('#')[-1] if '#' in op_type_full else op_type_full
            op_data = {'feature': result.get('featureName', {}).get('value', 'unknown'), 'operation_type': op_type, 'tool_diameter': float(result.get('toolDia', {}).get('value', 0)), 'feed': float(result.get('feed', {}).get('value', 0)), 'rpm': int(float(result.get('rpm', {}).get('value', 0))), 'stepover': float(result.get('stepover', {}).get('value', 0)) if result.get('stepover') else None, 'stepdown': float(result.get('stepdown', {}).get('value', 0)) if result.get('stepdown') else None}
            operations.append(op_data)
        return operations
    except Exception as e:
        return []


def generate_parameters_with_retrieved_data(query_text: str, feature_info: Dict, graph_data: List[Dict], temperature: float=0.0) -> Dict:
    if not graph_data:
        prompt = PROMPTS['answer_user_fallback'].format(query_text=query_text)
    else:
        graph_context = 'I found the following similar machining cases in the database:\n\n'
        for i, op in enumerate(graph_data[:5], 1):
            graph_context += f"{i}. {op['operation_type']}:\n"
            graph_context += f"   - Tool: {op['tool_diameter']}mm\n"
            graph_context += f"   - Feed: {op['feed']} mm/min\n"
            graph_context += f"   - RPM: {op['rpm']}\n"
            if op['stepover']:
                graph_context += f"   - Stepover: {op['stepover']}mm\n"
            if op['stepdown']:
                graph_context += f"   - Stepdown: {op['stepdown']}mm\n"
            graph_context += '\n'
        prompt = PROMPTS['answer_user_context'].format(query_text=query_text, graph_context=graph_context)
    try:
        start_time = time.time()
        response = client.chat.completions.create(model=MODEL, messages=[{'role': 'system', 'content': PROMPTS['answer_system']}, {'role': 'user', 'content': prompt}], temperature=TEMPERATURE, max_tokens=OPTIONS['answer_max_tokens'])
        answer = response.choices[0].message.content.strip()
        latency = time.time() - start_time
        return {'success': True, 'response': answer, 'tokens': response.usage.total_tokens, 'latency': latency, 'feature_info': feature_info, 'graph_data_count': len(graph_data)}
    except Exception as e:
        return {'success': False, 'error': str(e), 'feature_info': feature_info, 'graph_data_count': len(graph_data)}


def parse_generated_parameters(llm_response: str) -> Dict:
    if not llm_response:
        return {'operations': []}
    normalized = llm_response.replace('**', '').replace('__', '')
    normalized = normalized.replace('Φ', 'φ').replace('Ø', 'φ')
    m = re.search('Machining\\s+Operations\\s*:\\s*(.*?)(?:\\n\\s*Notes\\s*:|\\Z)', normalized, re.IGNORECASE | re.DOTALL)
    section = m.group(1) if m else normalized
    operations = []
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        name_match = re.match('^\\s*\\d+[\\.\\)]\\s*([^:]+):', stripped)
        if not name_match:
            continue
        op_name = name_match.group(1).strip()
        tool_match = re.search('Tool(?:\\s+Diameter)?\\s*[:=]?\\s*(?:φ\\s*)?([0-9]+(?:\\.[0-9]+)?)\\s*mm', stripped, re.IGNORECASE)
        feed_match = re.search('Feed(?:\\s*Rate)?\\s*[:=]?\\s*([0-9][0-9,]*(?:\\.[0-9]+)?)\\s*(?:mm/min|mm\\s*/\\s*min)?', stripped, re.IGNORECASE)
        rpm_match = re.search('(?:RPM|Spindle\\s*Speed)\\s*[:=]?\\s*([0-9][0-9,]*(?:\\.[0-9]+)?)', stripped, re.IGNORECASE)
        if not rpm_match:
            rpm_match = re.search('([0-9][0-9,]*(?:\\.[0-9]+)?)\\s*RPM', stripped, re.IGNORECASE)
        if tool_match and feed_match and rpm_match:
            operations.append({'operation_type': op_name, 'tool_diameter': float(tool_match.group(1).replace(',', '')), 'feed': float(feed_match.group(1).replace(',', '')), 'rpm': float(rpm_match.group(1).replace(',', '')), 'stepover': None, 'stepdown': None})
    return {'operations': operations}


def tolerance_evaluation_gpt4o_llm_graph(pred_ops, gt_ops):
    if len(pred_ops) == 0 or len(gt_ops) == 0:
        return {'total_score': 0.0, 'tool_score': 0.0, 'feed_score': 0.0, 'rpm_score': 0.0}
    scores = {}
    tool_errors = []
    for pred_op in pred_ops:
        best_error = float('inf')
        for gt_op in gt_ops:
            if gt_op['tool_diameter'] > 0:
                error = abs(pred_op['tool_diameter'] - gt_op['tool_diameter']) / gt_op['tool_diameter']
                best_error = min(best_error, error)
        tool_errors.append(best_error)
    scores['tool_score'] = sum((1 for e in tool_errors if e <= 0.2)) / len(tool_errors)
    feed_errors = []
    for pred_op in pred_ops:
        best_error = float('inf')
        for gt_op in gt_ops:
            if gt_op['feed'] > 0:
                error = abs(pred_op['feed'] - gt_op['feed']) / gt_op['feed']
                best_error = min(best_error, error)
        feed_errors.append(best_error)
    scores['feed_score'] = sum((1 for e in feed_errors if e <= 0.2)) / len(feed_errors)
    rpm_errors = []
    for pred_op in pred_ops:
        best_error = float('inf')
        for gt_op in gt_ops:
            if gt_op['rpm'] > 0:
                error = abs(pred_op['rpm'] - gt_op['rpm']) / gt_op['rpm']
                best_error = min(best_error, error)
        rpm_errors.append(best_error)
    scores['rpm_score'] = sum((1 for e in rpm_errors if e <= 0.2)) / len(rpm_errors)
    total_score = scores['tool_score'] * 0.4 + scores['feed_score'] * 0.2 + scores['rpm_score'] * 0.2
    scores['total_score'] = total_score
    return scores


def categorical_evaluation_gpt4o_llm_graph(pred_ops, gt_ops, query_info):
    if len(pred_ops) == 0:
        return {'total_score': 0.0, 'operation_presence': 0.0, 'tool_appropriateness': 0.0, 'parameter_sanity': 0.0}
    scores = {}
    gt_keywords = set()
    for op in gt_ops:
        name = op['operation_name'].lower()
        if 'center' in name:
            gt_keywords.add('center')
        if 'drill' in name:
            gt_keywords.add('drill')
        if 'rough' in name:
            gt_keywords.add('rough')
        if 'finish' in name:
            gt_keywords.add('finish')
    pred_keywords = set()
    for op in pred_ops:
        name = op.get('operation_type', op.get('operation_name', '')).lower()
        if 'center' in name:
            pred_keywords.add('center')
        if 'drill' in name:
            pred_keywords.add('drill')
        if 'rough' in name:
            pred_keywords.add('rough')
        if 'finish' in name:
            pred_keywords.add('finish')
    if len(gt_keywords) > 0:
        scores['operation_presence'] = len(gt_keywords & pred_keywords) / len(gt_keywords)
    else:
        scores['operation_presence'] = 0.5
    expected = query_info.get('expected', {})
    feature_size = expected.get('diameter', expected.get('sizeX', 100))
    tool_appropriate_count = 0
    for pred_op in pred_ops:
        if pred_op['tool_diameter'] <= feature_size * 1.1:
            tool_appropriate_count += 1
    scores['tool_appropriateness'] = tool_appropriate_count / len(pred_ops)
    feed_ok = 0
    rpm_ok = 0
    for pred_op in pred_ops:
        if 10 <= pred_op['feed'] <= 10000:
            feed_ok += 1
        if 100 <= pred_op['rpm'] <= 30000:
            rpm_ok += 1
    scores['parameter_sanity'] = (feed_ok + rpm_ok) / (2 * len(pred_ops))
    total_score = scores['operation_presence'] * 0.4 + scores['tool_appropriateness'] * 0.3 + scores['parameter_sanity'] * 0.3
    scores['total_score'] = total_score
    return scores


def check_hallucination_gpt4o_llm_graph(pred_ops, gt_ops):
    hallucinations = []
    for pred_op in pred_ops:
        if pred_op['tool_diameter'] > 100:
            hallucinations.append({'type': 'unrealistic_tool_size', 'value': pred_op['tool_diameter'], 'operation': pred_op.get('operation_type', pred_op.get('operation_name', ''))})
        if pred_op['feed'] > 10000 or pred_op['feed'] < 1:
            hallucinations.append({'type': 'unrealistic_feed', 'value': pred_op['feed'], 'operation': pred_op.get('operation_type', pred_op.get('operation_name', ''))})
        if pred_op['rpm'] > 50000 or pred_op['rpm'] < 50:
            hallucinations.append({'type': 'unrealistic_rpm', 'value': pred_op['rpm'], 'operation': pred_op.get('operation_type', pred_op.get('operation_name', ''))})
    if len(gt_ops) > 0:
        gt_tool_range = [op['tool_diameter'] for op in gt_ops]
        min_gt_tool = min(gt_tool_range)
        max_gt_tool = max(gt_tool_range)
        for pred_op in pred_ops:
            if pred_op['tool_diameter'] > max_gt_tool * 3 or pred_op['tool_diameter'] < min_gt_tool * 0.3:
                hallucinations.append({'type': 'tool_out_of_range', 'value': pred_op['tool_diameter'], 'operation': pred_op.get('operation_type', pred_op.get('operation_name', '')), 'expected_range': f'{min_gt_tool}~{max_gt_tool}mm'})
    return {'has_hallucination': len(hallucinations) > 0, 'hallucination_count': len(hallucinations), 'details': hallucinations}


def evaluate_single_query(query_data: Dict, temperature: float=0.0) -> Dict:
    query_id = query_data.get('id')
    query_text = query_data.get('query')
    result = {'query_id': query_id, 'query': query_text, 'success': False}
    gt_ops = get_ground_truth_from_graphdb_gpt4o_llm_graph(query_data)
    if gt_ops is None or len(gt_ops) == 0:
        result['error'] = 'No ground truth available'
        return result
    sparql_result = generate_sparql_with_llm(query_text)
    if not sparql_result:
        result['error'] = 'SPARQL generation failed'
        return result
    feature_info = sparql_result.get('extracted_dimensions', {})
    feature_type = sparql_result.get('feature_type')
    sparql_query = sparql_result.get('sparql_query')
    graph_data = execute_sparql(sparql_query)
    if graph_data:
        for i, op in enumerate(graph_data[:3], 1):
            pass
    else:
        pass
    generation_result = generate_parameters_with_retrieved_data(query_text, feature_info, graph_data, temperature)
    if not generation_result.get('success'):
        result['error'] = generation_result.get('error', 'Unknown error')
        return result
    llm_response = generation_result['response']
    parsed_params = parse_generated_parameters(llm_response)
    pred_ops = parsed_params.get('operations', [])
    if not pred_ops:
        result['error'] = 'Parsing failed'
        return result
    else:
        for op in pred_ops:
            pass
    tolerance_scores = tolerance_evaluation_gpt4o_llm_graph(pred_ops, gt_ops)
    categorical_scores = categorical_evaluation_gpt4o_llm_graph(pred_ops, gt_ops, query_data)
    hallucination_check = check_hallucination_gpt4o_llm_graph(pred_ops, gt_ops)
    result.update({'success': True, 'feature_info': feature_info, 'sparql_query': sparql_query, 'graph_data_count': len(graph_data), 'ground_truth': gt_ops, 'prediction': pred_ops, 'gpt_answer': llm_response, 'tokens': generation_result['tokens'], 'latency': generation_result['latency'], 'tolerance_scores': tolerance_scores, 'categorical_scores': categorical_scores, 'hallucination': hallucination_check})
    return result


def zero_tolerance_scores() -> Dict:
    return {'total_score': 0.0, 'operation_count_match': 0.0, 'tool_score': 0.0, 'feed_score': 0.0, 'rpm_score': 0.0}


def zero_categorical_scores() -> Dict:
    return {'total_score': 0.0, 'operation_presence': 0.0, 'tool_appropriateness': 0.0, 'parameter_sanity': 0.0}


def empty_hallucination() -> Dict:
    return {'has_hallucination': False, 'hallucination_count': 0, 'details': []}


def safe_float(binding: Dict, key: str, default: float=0.0) -> float:
    try:
        return float(binding.get(key, {}).get('value', default))
    except (TypeError, ValueError):
        return float(default)


def get_ground_truth_exact(query_info: Dict) -> Optional[List[Dict]]:
    if not os.getenv("GRAPHDB_ENDPOINT"):
        return query_info["ground_truth"][CURRENT]
    feature_name = query_info.get('feature_name')
    if not feature_name:
        return None
    if not re.fullmatch('[A-Za-z_][A-Za-z0-9_\\-]*', feature_name):
        return None
    sparql = graph_client()
    sparql.setReturnFormat(SPARQL_JSON)
    query = PROMPTS['ground_truth_sparql'].format(feature_name=feature_name)
    try:
        select_query(sparql, query)
        results = sparql.query().convert()
        operations = []
        for row in results['results']['bindings']:
            op_name = row.get('opName', {}).get('value') or row.get('resolvedOpName', {}).get('value') or ''
            operations.append({'feature_name': feature_name, 'operation_name': op_name, 'tool_diameter': safe_float(row, 'toolDia'), 'feed': safe_float(row, 'feed'), 'rpm': safe_float(row, 'rpm'), 'stepover': safe_float(row, 'stepover'), 'stepdown': safe_float(row, 'stepdown')})
        return operations if operations else None
    except Exception as e:
        return None


def understand_query_with_llm(query_text: str) -> Dict:
    prompt = PROMPTS['stage1_user'].format(query_text=query_text)
    start = time.perf_counter()
    try:
        response = client.chat.completions.create(model=MODEL, messages=[{'role': 'system', 'content': PROMPTS['stage1_system']}, {'role': 'user', 'content': prompt}], temperature=TEMPERATURE, max_tokens=OPTIONS['stage1_max_tokens'])
        latency = time.perf_counter() - start
        answer = (response.choices[0].message.content or '').strip()
        if '```json' in answer:
            answer = answer.split('```json', 1)[1].split('```', 1)[0].strip()
        elif '```' in answer:
            answer = answer.split('```', 1)[1].split('```', 1)[0].strip()
        info = json.loads(answer)
        allowed = {'Through_Hole', 'Blind_Hole', 'Rectangular_Pocket', 'Circular_End_Pocket'}
        if info.get('feature_type') not in allowed:
            return {'success': False, 'error': f"invalid_feature_type:{info.get('feature_type')}", 'raw_response': answer, 'latency': latency, 'tokens': response.usage.total_tokens}
        for key in ('diameter', 'depth', 'sizeX', 'sizeY'):
            value = info.get(key)
            if value is not None:
                try:
                    info[key] = float(value)
                except (TypeError, ValueError):
                    info[key] = None
        return {'success': True, 'feature_info': info, 'raw_response': answer, 'latency': latency, 'tokens': response.usage.total_tokens}
    except Exception as e:
        return {'success': False, 'error': str(e), 'raw_response': '', 'latency': time.perf_counter() - start, 'tokens': 0}


def _range_filter(var_name: str, value: Optional[float], tolerance: float) -> str:
    if value is None or value <= 0:
        return ''
    lo = value * (1.0 - tolerance)
    hi = value * (1.0 + tolerance)
    return f'FILTER(?{var_name} >= {lo:.10f} && ?{var_name} <= {hi:.10f})'


def _distance_term(var_name: str, value: Optional[float]) -> Optional[str]:
    if value is None or value <= 0:
        return None
    return f'(ABS(?{var_name} - {value:.10f}) / {value:.10f})'


def query_graphdb_template(feature_info: Dict) -> Dict:
    start = time.perf_counter()
    if not feature_info:
        return {'success': False, 'error': 'missing_feature_info', 'operations': [], 'latency': time.perf_counter() - start, 'sparql': '', 'retrieved_feature': None}
    feature_type = feature_info.get('feature_type')
    diameter = feature_info.get('diameter')
    depth = feature_info.get('depth')
    size_x = feature_info.get('sizeX')
    size_y = feature_info.get('sizeY')
    if feature_type in {'Through_Hole', 'Blind_Hole', 'Circular_End_Pocket'}:
        if diameter is None or diameter <= 0:
            return {'success': False, 'error': 'diameter_missing', 'operations': [], 'latency': time.perf_counter() - start, 'sparql': '', 'retrieved_feature': None}
        geometry_triples = '?feature ex:lengthX ?diameter .'
        filters = [_range_filter('diameter', diameter, GEOMETRY_TOLERANCE)]
        distance_terms = [_distance_term('diameter', diameter)]
        if depth is not None and depth > 0:
            geometry_triples += '\n        ?feature ex:lengthZ ?depth .'
            filters.append(_range_filter('depth', depth, GEOMETRY_TOLERANCE))
            distance_terms.append(_distance_term('depth', depth))
    elif feature_type == 'Rectangular_Pocket':
        if size_x is None or size_y is None or size_x <= 0 or (size_y <= 0):
            return {'success': False, 'error': 'rectangular_size_missing', 'operations': [], 'latency': time.perf_counter() - start, 'sparql': '', 'retrieved_feature': None}
        geometry_triples = '\n        ?feature ex:lengthX ?sizeX ;\n                 ex:lengthY ?sizeY .\n        '.strip()
        filters = [_range_filter('sizeX', size_x, GEOMETRY_TOLERANCE), _range_filter('sizeY', size_y, GEOMETRY_TOLERANCE)]
        distance_terms = [_distance_term('sizeX', size_x), _distance_term('sizeY', size_y)]
        if depth is not None and depth > 0:
            geometry_triples += '\n        ?feature ex:lengthZ ?depth .'
            filters.append(_range_filter('depth', depth, GEOMETRY_TOLERANCE))
            distance_terms.append(_distance_term('depth', depth))
    else:
        return {'success': False, 'error': f'unsupported_feature_type:{feature_type}', 'operations': [], 'latency': time.perf_counter() - start, 'sparql': '', 'retrieved_feature': None}
    filters = [f for f in filters if f]
    distance_terms = [d for d in distance_terms if d]
    distance_expr = ' + '.join(distance_terms) if distance_terms else '0'
    if feature_type in {'Through_Hole', 'Blind_Hole'}:
        op_filter = 'FILTER(?opType IN (ex:Center_Drilling, ex:Drilling, ex:Roughing, ex:Finishing))'
    else:
        op_filter = 'FILTER(?opType IN (ex:Roughing, ex:Finishing))'
    filter_text = '\n        '.join(filters)
    sparql_query = PROMPTS['retrieval_sparql'].format(feature_type=feature_type, geometry_triples=geometry_triples, filter_text=filter_text, op_filter=op_filter, distance_expr=distance_expr)
    try:
        sparql = graph_client()
        sparql.setReturnFormat(SPARQL_JSON)
        select_query(sparql, sparql_query)
        results = sparql.query().convert()
        rows = results['results']['bindings']
        if not rows:
            return {'success': False, 'error': 'no_graphdb_match', 'operations': [], 'latency': time.perf_counter() - start, 'sparql': sparql_query, 'retrieved_feature': None}
        nearest_feature = rows[0].get('featureName', {}).get('value', '')
        nearest_rows = [row for row in rows if row.get('featureName', {}).get('value', '') == nearest_feature]
        operations = []
        for row in nearest_rows:
            op_type_uri = row.get('opType', {}).get('value', '')
            op_type = op_type_uri.split('#')[-1] if '#' in op_type_uri else op_type_uri
            op_name = row.get('opName', {}).get('value') or row.get('resolvedOpName', {}).get('value') or op_type
            operations.append({'feature_name': nearest_feature, 'operation_name': op_name, 'operation_type': op_type, 'tool_diameter': safe_float(row, 'toolDia'), 'feed': safe_float(row, 'feed'), 'rpm': safe_float(row, 'rpm'), 'stepover': safe_float(row, 'stepover'), 'stepdown': safe_float(row, 'stepdown'), 'distance': safe_float(row, 'distance')})
        return {'success': bool(operations), 'error': None if operations else 'nearest_feature_has_no_operations', 'operations': operations, 'latency': time.perf_counter() - start, 'sparql': sparql_query, 'retrieved_feature': nearest_feature, 'candidate_row_count': len(rows)}
    except Exception as e:
        return {'success': False, 'error': str(e), 'operations': [], 'latency': time.perf_counter() - start, 'sparql': sparql_query, 'retrieved_feature': None}


def create_structured_prompt(query_text: str, graphdb_results: List[Dict]) -> str:
    if not graphdb_results:
        return ''
    feature_name = graphdb_results[0].get('feature_name', 'Similar Feature')
    context_lines = ['Manufacturing Database Reference', f'Nearest similar feature: {feature_name}', f'Proven operation sequence: {len(graphdb_results)} operations', '']
    for idx, op in enumerate(graphdb_results, 1):
        context_lines.extend([f"{idx}. {op['operation_name']} ({op.get('operation_type', '')})", f"   Tool Diameter: {op['tool_diameter']} mm", f"   Feed Rate: {op['feed']} mm/min", f"   Spindle Speed: {op['rpm']} RPM", f"   Stepover: {op['stepover']} mm", f"   Stepdown: {op['stepdown']} mm", ''])
    required_lines = []
    for idx, op in enumerate(graphdb_results, 1):
        required_lines.append(f"{idx}. {op['operation_name']}: Tool φ__mm, Feed __mm/min, RPM __, Stepover __mm, Stepdown __mm")
    prompt = PROMPTS['answer_user'].format(value_0=chr(10).join(context_lines), query_text=query_text, value_2=len(graphdb_results), value_3=chr(10).join(required_lines))
    return prompt


def run_gpt4o_structured(prompt: str) -> Dict:
    start = time.perf_counter()
    try:
        response = client.chat.completions.create(model=MODEL, messages=[{'role': 'system', 'content': PROMPTS['answer_system']}, {'role': 'user', 'content': prompt}], max_tokens=OPTIONS['answer_max_tokens'], temperature=TEMPERATURE)
        return {'success': True, 'answer': response.choices[0].message.content or '', 'latency': time.perf_counter() - start, 'tokens': response.usage.total_tokens, 'finish_reason': response.choices[0].finish_reason}
    except Exception as e:
        return {'success': False, 'answer': '', 'latency': time.perf_counter() - start, 'tokens': 0, 'finish_reason': None, 'error': str(e)}


def parse_llm_answer_gpt4o_llm_template_graph(answer_text: str) -> List[Dict]:
    if not answer_text or not answer_text.strip():
        return []
    section_match = re.search('Machining\\s+Operations\\s*:\\s*(.*)', answer_text, flags=re.IGNORECASE | re.DOTALL)
    if not section_match:
        return []
    section = section_match.group(1)
    section = re.split('\\n\\s*Notes\\s*:', section, maxsplit=1, flags=re.IGNORECASE)[0]
    operations = []
    pattern = re.compile('^\\s*(?:\\d+\\.\\s*)?(?P<name>[^:\\n]+?)\\s*:\\s*Tool\\s*[φØ]?\\s*(?P<tool>\\d+(?:\\.\\d+)?)\\s*mm\\s*,?\\s*Feed\\s*(?P<feed>\\d+(?:\\.\\d+)?)\\s*mm/min\\s*,?\\s*RPM\\s*(?P<rpm>\\d+(?:\\.\\d+)?)\\s*,?\\s*Stepover\\s*(?P<stepover>\\d+(?:\\.\\d+)?)\\s*mm\\s*,?\\s*Stepdown\\s*(?P<stepdown>\\d+(?:\\.\\d+)?)\\s*mm\\s*$', flags=re.IGNORECASE)
    for line in section.splitlines():
        line = line.strip()
        if not line:
            continue
        match = pattern.match(line)
        if not match:
            continue
        operations.append({'operation_name': match.group('name').strip(), 'tool_diameter': float(match.group('tool')), 'feed': float(match.group('feed')), 'rpm': float(match.group('rpm')), 'stepover': float(match.group('stepover')), 'stepdown': float(match.group('stepdown'))})
    return operations


def tolerance_evaluation_gpt4o_llm_template_graph(pred_ops: List[Dict], gt_ops: List[Dict], tolerance: float=0.2) -> Dict:
    if len(pred_ops) == 0 or len(gt_ops) == 0:
        return zero_tolerance_scores()
    scores = {}
    scores['operation_count_match'] = 1.0 if len(pred_ops) == len(gt_ops) else min(len(pred_ops), len(gt_ops)) / max(len(pred_ops), len(gt_ops))
    tool_errors = []
    feed_errors = []
    rpm_errors = []
    for pred_op, gt_op in zip(pred_ops, gt_ops):
        if gt_op['tool_diameter'] > 0:
            tool_error = abs(pred_op['tool_diameter'] - gt_op['tool_diameter']) / gt_op['tool_diameter']
            tool_errors.append(1.0 if tool_error <= 0.1 else max(0.0, 1.0 - (tool_error - 0.1) * 5.0))
        if gt_op['feed'] > 0:
            feed_error = abs(pred_op['feed'] - gt_op['feed']) / gt_op['feed']
            feed_errors.append(1.0 if feed_error <= tolerance else max(0.0, 1.0 - (feed_error - tolerance) * 2.0))
        if gt_op['rpm'] > 0:
            rpm_error = abs(pred_op['rpm'] - gt_op['rpm']) / gt_op['rpm']
            rpm_errors.append(1.0 if rpm_error <= tolerance else max(0.0, 1.0 - (rpm_error - tolerance) * 2.0))
    scores['tool_score'] = sum(tool_errors) / len(tool_errors) if tool_errors else 0.0
    scores['feed_score'] = sum(feed_errors) / len(feed_errors) if feed_errors else 0.0
    scores['rpm_score'] = sum(rpm_errors) / len(rpm_errors) if rpm_errors else 0.0
    scores['total_score'] = scores['operation_count_match'] * 0.2 + scores['tool_score'] * 0.4 + scores['feed_score'] * 0.2 + scores['rpm_score'] * 0.2
    return scores


def categorical_evaluation_gpt4o_llm_template_graph(pred_ops: List[Dict], gt_ops: List[Dict], query_info: Dict) -> Dict:
    if len(pred_ops) == 0:
        return zero_categorical_scores()
    scores = {}
    gt_keywords = set()
    pred_keywords = set()
    for op in gt_ops:
        name = op['operation_name'].lower()
        for keyword in ['center', 'drill', 'rough', 'finish']:
            if keyword in name:
                gt_keywords.add(keyword)
    for op in pred_ops:
        name = op['operation_name'].lower()
        for keyword in ['center', 'drill', 'rough', 'finish']:
            if keyword in name:
                pred_keywords.add(keyword)
    scores['operation_presence'] = len(gt_keywords & pred_keywords) / len(gt_keywords) if gt_keywords else 0.5
    expected = query_info.get('expected', {})
    feature_size = expected.get('diameter', expected.get('sizeX', 100))
    if not isinstance(feature_size, (int, float)) or feature_size <= 0:
        feature_size = 100
    scores['tool_appropriateness'] = sum((1 for op in pred_ops if op['tool_diameter'] <= float(feature_size) * 1.1)) / len(pred_ops)
    feed_ok = sum((1 for op in pred_ops if 10 <= op['feed'] <= 10000))
    rpm_ok = sum((1 for op in pred_ops if 100 <= op['rpm'] <= 30000))
    scores['parameter_sanity'] = (feed_ok + rpm_ok) / (2 * len(pred_ops))
    scores['total_score'] = scores['operation_presence'] * 0.4 + scores['tool_appropriateness'] * 0.3 + scores['parameter_sanity'] * 0.3
    return scores


def check_hallucination_gpt4o_llm_template_graph(pred_ops: List[Dict], gt_ops: List[Dict]) -> Dict:
    flags = []
    for pred_op in pred_ops:
        if pred_op['tool_diameter'] > 100:
            flags.append({'type': 'unrealistic_tool_size', 'value': pred_op['tool_diameter'], 'operation': pred_op['operation_name']})
        if pred_op['feed'] > 10000 or pred_op['feed'] < 1:
            flags.append({'type': 'unrealistic_feed', 'value': pred_op['feed'], 'operation': pred_op['operation_name']})
        if pred_op['rpm'] > 50000 or pred_op['rpm'] < 50:
            flags.append({'type': 'unrealistic_rpm', 'value': pred_op['rpm'], 'operation': pred_op['operation_name']})
    if gt_ops:
        tool_values = [op['tool_diameter'] for op in gt_ops if op['tool_diameter'] > 0]
        if tool_values:
            mn, mx = (min(tool_values), max(tool_values))
            for pred_op in pred_ops:
                if pred_op['tool_diameter'] > mx * 3 or pred_op['tool_diameter'] < mn * 0.3:
                    flags.append({'type': 'tool_out_of_range', 'value': pred_op['tool_diameter'], 'operation': pred_op['operation_name'], 'expected_range': f'{mn}~{mx}mm'})
    return {'has_hallucination': bool(flags), 'hallucination_count': len(flags), 'details': flags}


def evaluate_single(query_info: Dict, pass_idx: int) -> Dict:
    query_id = query_info.get('id', '')
    query_text = query_info.get('query', '')
    record = {'id': query_id, 'base_id': query_info.get('base_id'), 'feature_name': query_info.get('feature_name'), 'variant': query_info.get('variant'), 'difficulty': query_info.get('difficulty'), 'feature_type': query_info.get('feature_type'), 'query': query_text, 'status': 'started', 'pass': pass_idx, 'temperature': TEMPERATURE, 'model': MODEL, 'method': 'GPT-4o + GraphDB + Structured Template', 'feature_info': None, 'retrieved_feature': None, 'retrieved_operations': [], 'retrieval_target_hit': False, 'ground_truth': [], 'prediction': [], 'gpt_answer': '', 'stage1_raw_response': '', 'stage2_sparql': '', 'structured_prompt': '', 'stage1_latency': 0.0, 'stage2_latency': 0.0, 'stage3_latency': 0.0, 'total_latency': 0.0, 'stage1_tokens': 0, 'stage3_tokens': 0, 'total_tokens': 0, 'tolerance_scores': zero_tolerance_scores(), 'categorical_scores': zero_categorical_scores(), 'hallucination': empty_hallucination(), 'error': None}
    total_start = time.perf_counter()
    gt_ops = get_ground_truth_exact(query_info)
    if not gt_ops:
        record['status'] = 'gt_failure'
        record['error'] = 'Exact ground truth could not be retrieved.'
        record['total_latency'] = time.perf_counter() - total_start
        return record
    record['ground_truth'] = gt_ops
    stage1 = understand_query_with_llm(query_text)
    record['stage1_latency'] = stage1.get('latency', 0.0)
    record['stage1_tokens'] = stage1.get('tokens', 0)
    record['stage1_raw_response'] = stage1.get('raw_response', '')
    if not stage1.get('success'):
        record['status'] = 'stage1_failure'
        record['error'] = stage1.get('error')
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    feature_info = stage1['feature_info']
    record['feature_info'] = feature_info
    stage2 = query_graphdb_template(feature_info)
    record['stage2_latency'] = stage2.get('latency', 0.0)
    record['stage2_sparql'] = stage2.get('sparql', '')
    record['retrieved_feature'] = stage2.get('retrieved_feature')
    record['retrieved_operations'] = stage2.get('operations', [])
    record['retrieval_target_hit'] = bool(record['retrieved_feature']) and record['retrieved_feature'] == query_info.get('feature_name')
    if not stage2.get('success'):
        record['status'] = 'retrieval_failure'
        record['error'] = stage2.get('error')
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    retrieved_ops = stage2['operations']
    prompt = create_structured_prompt(query_text, retrieved_ops)
    record['structured_prompt'] = prompt
    if not prompt:
        record['status'] = 'prompt_failure'
        record['error'] = 'Structured prompt could not be created.'
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    stage3 = run_gpt4o_structured(prompt)
    record['stage3_latency'] = stage3.get('latency', 0.0)
    record['stage3_tokens'] = stage3.get('tokens', 0)
    record['total_tokens'] = record['stage1_tokens'] + record['stage3_tokens']
    record['gpt_answer'] = stage3.get('answer', '')
    if not stage3.get('success'):
        record['status'] = 'stage3_failure'
        record['error'] = stage3.get('error')
        record['total_latency'] = time.perf_counter() - total_start
        return record
    pred_ops = parse_llm_answer_gpt4o_llm_template_graph(record['gpt_answer'])
    record['prediction'] = pred_ops
    if not pred_ops:
        record['status'] = 'parse_failure'
        record['error'] = 'No valid operations parsed from Stage 3 response.'
        record['total_latency'] = time.perf_counter() - total_start
        return record
    record['tolerance_scores'] = tolerance_evaluation_gpt4o_llm_template_graph(pred_ops, gt_ops)
    record['categorical_scores'] = categorical_evaluation_gpt4o_llm_template_graph(pred_ops, gt_ops, query_info)
    record['hallucination'] = check_hallucination_gpt4o_llm_template_graph(pred_ops, gt_ops)
    record['status'] = 'ok'
    record['total_latency'] = time.perf_counter() - total_start
    return record


def run_gpt5(query_text):
    prompt = PROMPTS['answer_user'].format(query_text=query_text)
    start_time = time.time()
    try:
        response = client.chat.completions.create(model=MODEL, messages=[{'role': 'system', 'content': PROMPTS['answer_system']}, {'role': 'user', 'content': prompt}], max_completion_tokens=OPTIONS['answer_max_completion_tokens'])
        return {'answer': response.choices[0].message.content, 'latency': time.time() - start_time, 'tokens': response.usage.total_tokens}
    except Exception as e:
        return None


def parse_llm_answer_gpt5_llm_only(answer_text):
    if not answer_text:
        return []
    operations = []
    normalized = answer_text.replace('**', '').replace('__', '')
    normalized = normalized.replace('Φ', 'φ').replace('Ø', 'φ')
    lines = normalized.splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        op_name = None
        m_name = re.search('^(?:\\d+[\\.\\)]\\s*|[-*]\\s*)?([^:]+):', stripped)
        if m_name:
            op_name = m_name.group(1).strip()
        m_tool = re.search('(?:Tool(?:\\s+Diameter)?|Diameter)\\s*[:=]?\\s*(?:φ\\s*)?([0-9]+(?:\\.[0-9]+)?)\\s*mm', stripped, re.IGNORECASE)
        m_feed = re.search('Feed(?:\\s*Rate)?\\s*[:=]?\\s*([0-9][0-9,]*(?:\\.[0-9]+)?)\\s*(?:mm/min|mm\\s*/\\s*min)?', stripped, re.IGNORECASE)
        m_rpm = re.search('(?:RPM|Spindle\\s*Speed)\\s*[:=]?\\s*([0-9][0-9,]*(?:\\.[0-9]+)?)(?:\\s*RPM)?', stripped, re.IGNORECASE)
        if not m_rpm:
            m_rpm = re.search('([0-9][0-9,]*(?:\\.[0-9]+)?)\\s*RPM', stripped, re.IGNORECASE)
        if m_tool and m_feed and m_rpm:
            tool = float(m_tool.group(1).replace(',', ''))
            feed = float(m_feed.group(1).replace(',', ''))
            rpm = float(m_rpm.group(1).replace(',', ''))
            operations.append({'operation_name': op_name or f'Operation_{len(operations) + 1}', 'tool_diameter': tool, 'feed': feed, 'rpm': rpm, 'stepover': 0.0, 'stepdown': 0.0})
    if not operations:
        pattern = re.compile('(?:Tool(?:\\s+Diameter)?|Diameter)\\s*[:=]?\\s*(?:φ\\s*)?([0-9]+(?:\\.[0-9]+)?)\\s*mm.{0,160}?Feed(?:\\s*Rate)?\\s*[:=]?\\s*([0-9][0-9,]*(?:\\.[0-9]+)?).{0,160}?(?:RPM|Spindle\\s*Speed)\\s*[:=]?\\s*([0-9][0-9,]*(?:\\.[0-9]+)?)', re.IGNORECASE | re.DOTALL)
        for i, m in enumerate(pattern.finditer(normalized), start=1):
            operations.append({'operation_name': f'Operation_{i}', 'tool_diameter': float(m.group(1).replace(',', '')), 'feed': float(m.group(2).replace(',', '')), 'rpm': float(m.group(3).replace(',', '')), 'stepover': 0.0, 'stepdown': 0.0})
    return operations


def evaluate_query_gpt5_llm_only(q):
    meta = {k: q.get(k) for k in ['id', 'base_id', 'feature_name', 'variant', 'difficulty', 'feature_type', 'query']}
    gt = get_ground_truth_from_graphdb(q)
    if not gt:
        return {**meta, 'status': 'gt_failure', 'ground_truth': gt or [], 'prediction': [], 'gpt_answer': '', 'latency': 0.0, 'tokens': 0, **zero_scores()}
    gr = run_gpt5(q['query'])
    if gr is None:
        return {**meta, 'status': 'api_failure', 'ground_truth': gt, 'prediction': [], 'gpt_answer': '', 'latency': 0.0, 'tokens': 0, **zero_scores()}
    pred = parse_llm_answer_gpt5_llm_only(gr['answer'])
    if not pred:
        return {**meta, 'status': 'parse_failure', 'ground_truth': gt, 'prediction': [], 'gpt_answer': gr['answer'], 'latency': gr['latency'], 'tokens': gr['tokens'], **zero_scores()}
    return {**meta, 'status': 'ok', 'ground_truth': gt, 'prediction': pred, 'gpt_answer': gr['answer'], 'latency': gr['latency'], 'tokens': gr['tokens'], 'tolerance_scores': tolerance_evaluation(pred, gt), 'categorical_scores': categorical_evaluation(pred, gt, q), 'hallucination': check_hallucination(pred, gt)}


def generate_sparql_with_llm_gpt5_llm_graph(query_text: str) -> Dict:
    prompt = PROMPTS['stage1_user'].format(query_text=query_text, GRAPHDB_SCHEMA=GRAPHDB_SCHEMA)
    try:
        response = client.responses.create(model=MODEL, instructions=PROMPTS['stage1_system'], input=prompt, reasoning={'effort': REASONING_EFFORT}, max_output_tokens=OPTIONS['stage1_max_output_tokens'])
        answer = (response.output_text or '').strip()
        if '```json' in answer:
            answer = answer.split('```json')[1].split('```')[0].strip()
        elif '```' in answer:
            answer = answer.split('```')[1].split('```')[0].strip()
        result = json.loads(answer)
        if not result.get('feature_type') or not result.get('sparql_query'):
            return None
        return result
    except json.JSONDecodeError as e:
        return None
    except Exception as e:
        return None


def generate_parameters_with_retrieved_data_gpt5_llm_graph(query_text: str, feature_info: Dict, graph_data: List[Dict]) -> Dict:
    if not graph_data:
        prompt = PROMPTS['answer_user_fallback'].format(query_text=query_text)
    else:
        graph_context = 'I found the following similar machining cases in the database:\n\n'
        for i, op in enumerate(graph_data[:5], 1):
            graph_context += f"{i}. {op['operation_type']}:\n"
            graph_context += f"   - Tool: {op['tool_diameter']}mm\n"
            graph_context += f"   - Feed: {op['feed']} mm/min\n"
            graph_context += f"   - RPM: {op['rpm']}\n"
            if op['stepover']:
                graph_context += f"   - Stepover: {op['stepover']}mm\n"
            if op['stepdown']:
                graph_context += f"   - Stepdown: {op['stepdown']}mm\n"
            graph_context += '\n'
        prompt = PROMPTS['answer_user_context'].format(query_text=query_text, graph_context=graph_context)
    try:
        start_time = time.time()
        response = client.responses.create(model=MODEL, instructions=PROMPTS['answer_system'], input=prompt, reasoning={'effort': REASONING_EFFORT}, max_output_tokens=OPTIONS['answer_max_output_tokens'])
        answer = (response.output_text or '').strip()
        latency = time.time() - start_time
        usage = getattr(response, 'usage', None)
        total_tokens = int(getattr(usage, 'total_tokens', 0) or 0) if usage is not None else 0
        return {'success': True, 'response': answer, 'tokens': int(total_tokens or 0), 'latency': latency, 'feature_info': feature_info, 'graph_data_count': len(graph_data)}
    except Exception as e:
        return {'success': False, 'error': str(e), 'feature_info': feature_info, 'graph_data_count': len(graph_data)}


def evaluate_single_query_gpt5_llm_graph(query_data: Dict) -> Dict:
    query_id = query_data.get('id')
    query_text = query_data.get('query')
    result = {'query_id': query_id, 'query': query_text, 'success': False}
    gt_ops = get_ground_truth_from_graphdb_gpt4o_llm_graph(query_data)
    if gt_ops is None or len(gt_ops) == 0:
        result['error'] = 'No ground truth available'
        return result
    sparql_result = generate_sparql_with_llm_gpt5_llm_graph(query_text)
    if not sparql_result:
        result['error'] = 'SPARQL generation failed'
        return result
    feature_info = sparql_result.get('extracted_dimensions', {})
    feature_type = sparql_result.get('feature_type')
    sparql_query = sparql_result.get('sparql_query')
    graph_data = execute_sparql(sparql_query)
    if graph_data:
        for i, op in enumerate(graph_data[:3], 1):
            pass
    else:
        pass
    generation_result = generate_parameters_with_retrieved_data_gpt5_llm_graph(query_text, feature_info, graph_data)
    if not generation_result.get('success'):
        result['error'] = generation_result.get('error', 'Unknown error')
        return result
    llm_response = generation_result['response']
    parsed_params = parse_generated_parameters(llm_response)
    pred_ops = parsed_params.get('operations', [])
    if not pred_ops:
        result['error'] = 'Parsing failed'
        return result
    else:
        for op in pred_ops:
            pass
    tolerance_scores = tolerance_evaluation_gpt4o_llm_graph(pred_ops, gt_ops)
    categorical_scores = categorical_evaluation_gpt4o_llm_graph(pred_ops, gt_ops, query_data)
    hallucination_check = check_hallucination_gpt4o_llm_graph(pred_ops, gt_ops)
    result.update({'success': True, 'feature_info': feature_info, 'sparql_query': sparql_query, 'graph_data_count': len(graph_data), 'ground_truth': gt_ops, 'prediction': pred_ops, 'gpt_answer': llm_response, 'tokens': generation_result['tokens'], 'latency': generation_result['latency'], 'tolerance_scores': tolerance_scores, 'categorical_scores': categorical_scores, 'hallucination': hallucination_check})
    return result


def extract_json_object(text: str) -> str:
    if not text:
        raise ValueError('Empty model response')
    cleaned = text.strip()
    if '```json' in cleaned:
        cleaned = cleaned.split('```json', 1)[1].split('```', 1)[0].strip()
    elif '```' in cleaned:
        cleaned = cleaned.split('```', 1)[1].split('```', 1)[0].strip()
    start = cleaned.find('{')
    if start < 0:
        raise ValueError(f'No JSON object found in response: {cleaned[:200]}')
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_string:
            if escape:
                escape = False
            elif ch == '\\':
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return cleaned[start:i + 1]
    raise ValueError(f'Unterminated JSON object in response: {cleaned[:300]}')


def normalize_stage1_json_text(raw_text: str) -> str:
    obj_text = extract_json_object(raw_text)
    obj_text = re.sub(',\\s*([}\\]])', '\\1', obj_text)
    return obj_text


def openai_total_tokens(response) -> int:
    usage = getattr(response, 'usage', None)
    if usage is None:
        return 0
    total = getattr(usage, 'total_tokens', None)
    if total is not None:
        try:
            return int(total)
        except (TypeError, ValueError):
            pass
    inp = getattr(usage, 'input_tokens', 0) or 0
    out = getattr(usage, 'output_tokens', 0) or 0
    try:
        return int(inp) + int(out)
    except (TypeError, ValueError):
        return 0


def understand_query_with_llm_gpt5_llm_template_graph(query_text: str) -> Dict:
    prompt = PROMPTS['stage1_user'].format(query_text=query_text)
    start = time.perf_counter()
    try:
        response = client.responses.create(model=MODEL, instructions=PROMPTS['stage1_system'], input=prompt, reasoning={'effort': REASONING_EFFORT}, max_output_tokens=OPTIONS['stage1_max_output_tokens'])
        latency = time.perf_counter() - start
        answer = (response.output_text or '').strip()
        normalized_json = normalize_stage1_json_text(answer)
        info = json.loads(normalized_json)
        allowed = {'Through_Hole', 'Blind_Hole', 'Rectangular_Pocket', 'Circular_End_Pocket'}
        if info.get('feature_type') not in allowed:
            return {'success': False, 'error': f"invalid_feature_type:{info.get('feature_type')}", 'raw_response': answer, 'latency': latency, 'tokens': openai_total_tokens(response)}
        for key in ('diameter', 'depth', 'sizeX', 'sizeY'):
            value = info.get(key)
            if value is not None:
                try:
                    info[key] = float(value)
                except (TypeError, ValueError):
                    info[key] = None
        return {'success': True, 'feature_info': info, 'raw_response': answer, 'latency': latency, 'tokens': openai_total_tokens(response)}
    except Exception as e:
        return {'success': False, 'error': str(e), 'raw_response': '', 'latency': time.perf_counter() - start, 'tokens': 0}


def run_gpt5_structured(prompt: str) -> Dict:
    start = time.perf_counter()
    try:
        response = client.responses.create(model=MODEL, instructions=PROMPTS['answer_system'], input=prompt, reasoning={'effort': REASONING_EFFORT}, max_output_tokens=OPTIONS['answer_max_output_tokens'])
        total_tokens = openai_total_tokens(response)
        return {'success': True, 'answer': response.output_text or '', 'latency': time.perf_counter() - start, 'tokens': total_tokens, 'finish_reason': getattr(response, 'status', None)}
    except Exception as e:
        return {'success': False, 'answer': '', 'latency': time.perf_counter() - start, 'tokens': 0, 'finish_reason': None, 'error': str(e)}


def evaluate_single_gpt5_llm_template_graph(query_info: Dict, pass_idx: int) -> Dict:
    query_id = query_info.get('id', '')
    query_text = query_info.get('query', '')
    record = {'id': query_id, 'base_id': query_info.get('base_id'), 'feature_name': query_info.get('feature_name'), 'variant': query_info.get('variant'), 'difficulty': query_info.get('difficulty'), 'feature_type': query_info.get('feature_type'), 'query': query_text, 'status': 'started', 'pass': pass_idx, 'temperature': TEMPERATURE, 'reasoning_effort': REASONING_EFFORT, 'stage1_max_output_tokens': STAGE1_MAX_OUTPUT_TOKENS, 'stage3_max_output_tokens': STAGE3_MAX_OUTPUT_TOKENS, 'model': MODEL, 'method': 'GPT-5 + GraphDB + Structured Template', 'feature_info': None, 'retrieved_feature': None, 'retrieved_operations': [], 'retrieval_target_hit': False, 'ground_truth': [], 'prediction': [], 'gpt_answer': '', 'stage1_raw_response': '', 'stage2_sparql': '', 'structured_prompt': '', 'stage1_latency': 0.0, 'stage2_latency': 0.0, 'stage3_latency': 0.0, 'total_latency': 0.0, 'stage1_tokens': 0, 'stage3_tokens': 0, 'total_tokens': 0, 'tolerance_scores': zero_tolerance_scores(), 'categorical_scores': zero_categorical_scores(), 'hallucination': empty_hallucination(), 'error': None}
    total_start = time.perf_counter()
    gt_ops = get_ground_truth_exact(query_info)
    if not gt_ops:
        record['status'] = 'gt_failure'
        record['error'] = 'Exact ground truth could not be retrieved.'
        record['total_latency'] = time.perf_counter() - total_start
        return record
    record['ground_truth'] = gt_ops
    stage1 = understand_query_with_llm_gpt5_llm_template_graph(query_text)
    record['stage1_latency'] = stage1.get('latency', 0.0)
    record['stage1_tokens'] = stage1.get('tokens', 0)
    record['stage1_raw_response'] = stage1.get('raw_response', '')
    if not stage1.get('success'):
        record['status'] = 'stage1_failure'
        record['error'] = stage1.get('error')
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    feature_info = stage1['feature_info']
    record['feature_info'] = feature_info
    stage2 = query_graphdb_template(feature_info)
    record['stage2_latency'] = stage2.get('latency', 0.0)
    record['stage2_sparql'] = stage2.get('sparql', '')
    record['retrieved_feature'] = stage2.get('retrieved_feature')
    record['retrieved_operations'] = stage2.get('operations', [])
    record['retrieval_target_hit'] = bool(record['retrieved_feature']) and record['retrieved_feature'] == query_info.get('feature_name')
    if not stage2.get('success'):
        record['status'] = 'retrieval_failure'
        record['error'] = stage2.get('error')
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    retrieved_ops = stage2['operations']
    prompt = create_structured_prompt(query_text, retrieved_ops)
    record['structured_prompt'] = prompt
    if not prompt:
        record['status'] = 'prompt_failure'
        record['error'] = 'Structured prompt could not be created.'
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    stage3 = run_gpt5_structured(prompt)
    record['stage3_latency'] = stage3.get('latency', 0.0)
    record['stage3_tokens'] = stage3.get('tokens', 0)
    record['total_tokens'] = record['stage1_tokens'] + record['stage3_tokens']
    record['gpt_answer'] = stage3.get('answer', '')
    if not stage3.get('success'):
        record['status'] = 'stage3_failure'
        record['error'] = stage3.get('error')
        record['total_latency'] = time.perf_counter() - total_start
        return record
    pred_ops = parse_llm_answer_gpt4o_llm_template_graph(record['gpt_answer'])
    record['prediction'] = pred_ops
    if not pred_ops:
        record['status'] = 'parse_failure'
        record['error'] = 'No valid operations parsed from Stage 3 response.'
        record['total_latency'] = time.perf_counter() - total_start
        return record
    record['tolerance_scores'] = tolerance_evaluation_gpt4o_llm_template_graph(pred_ops, gt_ops)
    record['categorical_scores'] = categorical_evaluation_gpt4o_llm_template_graph(pred_ops, gt_ops, query_info)
    record['hallucination'] = check_hallucination_gpt4o_llm_template_graph(pred_ops, gt_ops)
    record['status'] = 'ok'
    record['total_latency'] = time.perf_counter() - total_start
    return record


def run_claude(query_text):
    prompt = PROMPTS['answer_user'].format(query_text=query_text)
    start_time = time.time()
    try:
        response = client.messages.create(model=MODEL, max_tokens=OPTIONS['answer_max_tokens'], temperature=TEMPERATURE, system=PROMPTS['answer_system'], messages=[{'role': 'user', 'content': prompt}])
        answer = ''.join((block.text for block in response.content if getattr(block, 'type', None) == 'text'))
        usage = getattr(response, 'usage', None)
        input_tokens = getattr(usage, 'input_tokens', 0) if usage else 0
        output_tokens = getattr(usage, 'output_tokens', 0) if usage else 0
        total_tokens = int((input_tokens or 0) + (output_tokens or 0))
        return {'answer': answer, 'latency': time.time() - start_time, 'tokens': total_tokens}
    except Exception as e:
        return None


def evaluate_query_claude_sonnet45_llm_only(q):
    meta = {k: q.get(k) for k in ['id', 'base_id', 'feature_name', 'variant', 'difficulty', 'feature_type', 'query']}
    gt = get_ground_truth_from_graphdb(q)
    if not gt:
        return {**meta, 'status': 'gt_failure', 'ground_truth': gt or [], 'prediction': [], 'gpt_answer': '', 'latency': 0.0, 'tokens': 0, **zero_scores()}
    gr = run_claude(q['query'])
    if gr is None:
        return {**meta, 'status': 'api_failure', 'ground_truth': gt, 'prediction': [], 'gpt_answer': '', 'latency': 0.0, 'tokens': 0, **zero_scores()}
    pred = parse_llm_answer_gpt5_llm_only(gr['answer'])
    if not pred:
        return {**meta, 'status': 'parse_failure', 'ground_truth': gt, 'prediction': [], 'gpt_answer': gr['answer'], 'latency': gr['latency'], 'tokens': gr['tokens'], **zero_scores()}
    return {**meta, 'status': 'ok', 'ground_truth': gt, 'prediction': pred, 'gpt_answer': gr['answer'], 'latency': gr['latency'], 'tokens': gr['tokens'], 'tolerance_scores': tolerance_evaluation(pred, gt), 'categorical_scores': categorical_evaluation(pred, gt, q), 'hallucination': check_hallucination(pred, gt)}


def generate_sparql_with_llm_claude_sonnet45_llm_graph(query_text: str) -> Dict:
    prompt = PROMPTS['stage1_user'].format(query_text=query_text, GRAPHDB_SCHEMA=GRAPHDB_SCHEMA)
    try:
        response = client.messages.create(model=MODEL, max_tokens=OPTIONS['stage1_max_tokens'], temperature=TEMPERATURE, system=PROMPTS['stage1_system'], messages=[{'role': 'user', 'content': prompt}])
        answer = ''.join((block.text for block in response.content if getattr(block, 'type', None) == 'text')).strip()
        if '```json' in answer:
            answer = answer.split('```json')[1].split('```')[0].strip()
        elif '```' in answer:
            answer = answer.split('```')[1].split('```')[0].strip()
        result = json.loads(answer)
        if not result.get('feature_type') or not result.get('sparql_query'):
            return None
        return result
    except json.JSONDecodeError as e:
        return None
    except Exception as e:
        return None


def generate_parameters_with_retrieved_data_claude_sonnet45_llm_graph(query_text: str, feature_info: Dict, graph_data: List[Dict], temperature: float=0.0) -> Dict:
    if not graph_data:
        prompt = PROMPTS['answer_user_fallback'].format(query_text=query_text)
    else:
        graph_context = 'I found the following similar machining cases in the database:\n\n'
        for i, op in enumerate(graph_data[:5], 1):
            graph_context += f"{i}. {op['operation_type']}:\n"
            graph_context += f"   - Tool: {op['tool_diameter']}mm\n"
            graph_context += f"   - Feed: {op['feed']} mm/min\n"
            graph_context += f"   - RPM: {op['rpm']}\n"
            if op['stepover']:
                graph_context += f"   - Stepover: {op['stepover']}mm\n"
            if op['stepdown']:
                graph_context += f"   - Stepdown: {op['stepdown']}mm\n"
            graph_context += '\n'
        prompt = PROMPTS['answer_user_context'].format(query_text=query_text, graph_context=graph_context)
    try:
        start_time = time.time()
        response = client.messages.create(model=MODEL, max_tokens=OPTIONS['answer_max_tokens'], temperature=TEMPERATURE, system=PROMPTS['answer_system'], messages=[{'role': 'user', 'content': prompt}])
        answer = ''.join((block.text for block in response.content if getattr(block, 'type', None) == 'text')).strip()
        latency = time.time() - start_time
        input_tokens = getattr(response.usage, 'input_tokens', 0)
        output_tokens = getattr(response.usage, 'output_tokens', 0)
        total_tokens = int((input_tokens or 0) + (output_tokens or 0))
        return {'success': True, 'response': answer, 'tokens': total_tokens, 'latency': latency, 'feature_info': feature_info, 'graph_data_count': len(graph_data)}
    except Exception as e:
        return {'success': False, 'error': str(e), 'feature_info': feature_info, 'graph_data_count': len(graph_data)}


def evaluate_single_query_claude_sonnet45_llm_graph(query_data: Dict, temperature: float=0.0) -> Dict:
    query_id = query_data.get('id')
    query_text = query_data.get('query')
    result = {'query_id': query_id, 'query': query_text, 'success': False}
    gt_ops = get_ground_truth_from_graphdb_gpt4o_llm_graph(query_data)
    if gt_ops is None or len(gt_ops) == 0:
        result['error'] = 'No ground truth available'
        return result
    sparql_result = generate_sparql_with_llm_claude_sonnet45_llm_graph(query_text)
    if not sparql_result:
        result['error'] = 'SPARQL generation failed'
        return result
    feature_info = sparql_result.get('extracted_dimensions', {})
    feature_type = sparql_result.get('feature_type')
    sparql_query = sparql_result.get('sparql_query')
    graph_data = execute_sparql(sparql_query)
    if graph_data:
        for i, op in enumerate(graph_data[:3], 1):
            pass
    else:
        pass
    generation_result = generate_parameters_with_retrieved_data_claude_sonnet45_llm_graph(query_text, feature_info, graph_data, temperature)
    if not generation_result.get('success'):
        result['error'] = generation_result.get('error', 'Unknown error')
        return result
    llm_response = generation_result['response']
    parsed_params = parse_generated_parameters(llm_response)
    pred_ops = parsed_params.get('operations', [])
    if not pred_ops:
        result['error'] = 'Parsing failed'
        return result
    else:
        for op in pred_ops:
            pass
    tolerance_scores = tolerance_evaluation_gpt4o_llm_graph(pred_ops, gt_ops)
    categorical_scores = categorical_evaluation_gpt4o_llm_graph(pred_ops, gt_ops, query_data)
    hallucination_check = check_hallucination_gpt4o_llm_graph(pred_ops, gt_ops)
    result.update({'success': True, 'feature_info': feature_info, 'sparql_query': sparql_query, 'graph_data_count': len(graph_data), 'ground_truth': gt_ops, 'prediction': pred_ops, 'gpt_answer': llm_response, 'tokens': generation_result['tokens'], 'latency': generation_result['latency'], 'tolerance_scores': tolerance_scores, 'categorical_scores': categorical_scores, 'hallucination': hallucination_check})
    return result


def understand_query_with_llm_claude_sonnet45_llm_template_graph(query_text: str) -> Dict:
    prompt = PROMPTS['stage1_user'].format(query_text=query_text)
    start = time.perf_counter()
    try:
        response = client.messages.create(model=MODEL, max_tokens=OPTIONS['stage1_max_tokens'], temperature=TEMPERATURE, system=PROMPTS['stage1_system'], messages=[{'role': 'user', 'content': prompt}])
        latency = time.perf_counter() - start
        answer = ''.join((block.text for block in response.content if getattr(block, 'type', None) == 'text')).strip()
        if '```json' in answer:
            answer = answer.split('```json', 1)[1].split('```', 1)[0].strip()
        elif '```' in answer:
            answer = answer.split('```', 1)[1].split('```', 1)[0].strip()
        info = json.loads(answer)
        allowed = {'Through_Hole', 'Blind_Hole', 'Rectangular_Pocket', 'Circular_End_Pocket'}
        if info.get('feature_type') not in allowed:
            return {'success': False, 'error': f"invalid_feature_type:{info.get('feature_type')}", 'raw_response': answer, 'latency': latency, 'tokens': int((getattr(response.usage, 'input_tokens', 0) or 0) + (getattr(response.usage, 'output_tokens', 0) or 0))}
        for key in ('diameter', 'depth', 'sizeX', 'sizeY'):
            value = info.get(key)
            if value is not None:
                try:
                    info[key] = float(value)
                except (TypeError, ValueError):
                    info[key] = None
        return {'success': True, 'feature_info': info, 'raw_response': answer, 'latency': latency, 'tokens': int((getattr(response.usage, 'input_tokens', 0) or 0) + (getattr(response.usage, 'output_tokens', 0) or 0))}
    except Exception as e:
        return {'success': False, 'error': str(e), 'raw_response': '', 'latency': time.perf_counter() - start, 'tokens': 0}


def run_claude_structured(prompt: str) -> Dict:
    start = time.perf_counter()
    try:
        response = client.messages.create(model=MODEL, max_tokens=OPTIONS['answer_max_tokens'], temperature=TEMPERATURE, system=PROMPTS['answer_system'], messages=[{'role': 'user', 'content': prompt}])
        answer = ''.join((block.text for block in response.content if getattr(block, 'type', None) == 'text')).strip()
        total_tokens = int((getattr(response.usage, 'input_tokens', 0) or 0) + (getattr(response.usage, 'output_tokens', 0) or 0))
        return {'success': True, 'answer': answer, 'latency': time.perf_counter() - start, 'tokens': total_tokens, 'finish_reason': getattr(response, 'stop_reason', None)}
    except Exception as e:
        return {'success': False, 'answer': '', 'latency': time.perf_counter() - start, 'tokens': 0, 'finish_reason': None, 'error': str(e)}


def evaluate_single_claude_sonnet45_llm_template_graph(query_info: Dict, pass_idx: int) -> Dict:
    query_id = query_info.get('id', '')
    query_text = query_info.get('query', '')
    record = {'id': query_id, 'base_id': query_info.get('base_id'), 'feature_name': query_info.get('feature_name'), 'variant': query_info.get('variant'), 'difficulty': query_info.get('difficulty'), 'feature_type': query_info.get('feature_type'), 'query': query_text, 'status': 'started', 'pass': pass_idx, 'temperature': TEMPERATURE, 'model': MODEL, 'method': 'Claude Sonnet 4.5 + GraphDB + Structured Template', 'feature_info': None, 'retrieved_feature': None, 'retrieved_operations': [], 'retrieval_target_hit': False, 'ground_truth': [], 'prediction': [], 'gpt_answer': '', 'stage1_raw_response': '', 'stage2_sparql': '', 'structured_prompt': '', 'stage1_latency': 0.0, 'stage2_latency': 0.0, 'stage3_latency': 0.0, 'total_latency': 0.0, 'stage1_tokens': 0, 'stage3_tokens': 0, 'total_tokens': 0, 'tolerance_scores': zero_tolerance_scores(), 'categorical_scores': zero_categorical_scores(), 'hallucination': empty_hallucination(), 'error': None}
    total_start = time.perf_counter()
    gt_ops = get_ground_truth_exact(query_info)
    if not gt_ops:
        record['status'] = 'gt_failure'
        record['error'] = 'Exact ground truth could not be retrieved.'
        record['total_latency'] = time.perf_counter() - total_start
        return record
    record['ground_truth'] = gt_ops
    stage1 = understand_query_with_llm_claude_sonnet45_llm_template_graph(query_text)
    record['stage1_latency'] = stage1.get('latency', 0.0)
    record['stage1_tokens'] = stage1.get('tokens', 0)
    record['stage1_raw_response'] = stage1.get('raw_response', '')
    if not stage1.get('success'):
        record['status'] = 'stage1_failure'
        record['error'] = stage1.get('error')
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    feature_info = stage1['feature_info']
    record['feature_info'] = feature_info
    stage2 = query_graphdb_template(feature_info)
    record['stage2_latency'] = stage2.get('latency', 0.0)
    record['stage2_sparql'] = stage2.get('sparql', '')
    record['retrieved_feature'] = stage2.get('retrieved_feature')
    record['retrieved_operations'] = stage2.get('operations', [])
    record['retrieval_target_hit'] = bool(record['retrieved_feature']) and record['retrieved_feature'] == query_info.get('feature_name')
    if not stage2.get('success'):
        record['status'] = 'retrieval_failure'
        record['error'] = stage2.get('error')
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    retrieved_ops = stage2['operations']
    prompt = create_structured_prompt(query_text, retrieved_ops)
    record['structured_prompt'] = prompt
    if not prompt:
        record['status'] = 'prompt_failure'
        record['error'] = 'Structured prompt could not be created.'
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    stage3 = run_claude_structured(prompt)
    record['stage3_latency'] = stage3.get('latency', 0.0)
    record['stage3_tokens'] = stage3.get('tokens', 0)
    record['total_tokens'] = record['stage1_tokens'] + record['stage3_tokens']
    record['gpt_answer'] = stage3.get('answer', '')
    if not stage3.get('success'):
        record['status'] = 'stage3_failure'
        record['error'] = stage3.get('error')
        record['total_latency'] = time.perf_counter() - total_start
        return record
    pred_ops = parse_llm_answer_gpt4o_llm_template_graph(record['gpt_answer'])
    record['prediction'] = pred_ops
    if not pred_ops:
        record['status'] = 'parse_failure'
        record['error'] = 'No valid operations parsed from Stage 3 response.'
        record['total_latency'] = time.perf_counter() - total_start
        return record
    record['tolerance_scores'] = tolerance_evaluation_gpt4o_llm_template_graph(pred_ops, gt_ops)
    record['categorical_scores'] = categorical_evaluation_gpt4o_llm_template_graph(pred_ops, gt_ops, query_info)
    record['hallucination'] = check_hallucination_gpt4o_llm_template_graph(pred_ops, gt_ops)
    record['status'] = 'ok'
    record['total_latency'] = time.perf_counter() - total_start
    return record


def run_gemini(query_text):
    prompt = PROMPTS['answer_user'].format(query_text=query_text)
    start_time = time.time()
    try:
        response = client.models.generate_content(model=MODEL, contents=prompt, config=types.GenerateContentConfig(system_instruction=PROMPTS['answer_system'], temperature=TEMPERATURE, max_output_tokens=OPTIONS['answer_max_output_tokens']))
        answer = response.text or ''
        usage = getattr(response, 'usage_metadata', None)
        total_tokens = 0
        if usage is not None:
            total_tokens = getattr(usage, 'total_token_count', None) or getattr(usage, 'total_tokens', None) or 0
        return {'answer': answer, 'latency': time.time() - start_time, 'tokens': int(total_tokens or 0)}
    except Exception as e:
        return None


def evaluate_query_gemini37_flash_llm_only(q):
    meta = {k: q.get(k) for k in ['id', 'base_id', 'feature_name', 'variant', 'difficulty', 'feature_type', 'query']}
    gt = get_ground_truth_from_graphdb(q)
    if not gt:
        return {**meta, 'status': 'gt_failure', 'ground_truth': gt or [], 'prediction': [], 'gpt_answer': '', 'latency': 0.0, 'tokens': 0, **zero_scores()}
    gr = run_gemini(q['query'])
    if gr is None:
        return {**meta, 'status': 'api_failure', 'ground_truth': gt, 'prediction': [], 'gpt_answer': '', 'latency': 0.0, 'tokens': 0, **zero_scores()}
    pred = parse_llm_answer_gpt5_llm_only(gr['answer'])
    if not pred:
        return {**meta, 'status': 'parse_failure', 'ground_truth': gt, 'prediction': [], 'gpt_answer': gr['answer'], 'latency': gr['latency'], 'tokens': gr['tokens'], **zero_scores()}
    return {**meta, 'status': 'ok', 'ground_truth': gt, 'prediction': pred, 'gpt_answer': gr['answer'], 'latency': gr['latency'], 'tokens': gr['tokens'], 'tolerance_scores': tolerance_evaluation(pred, gt), 'categorical_scores': categorical_evaluation(pred, gt, q), 'hallucination': check_hallucination(pred, gt)}


def generate_sparql_with_llm_gemini37_flash_llm_graph(query_text: str) -> Dict:
    prompt = PROMPTS['stage1_user'].format(query_text=query_text, GRAPHDB_SCHEMA=GRAPHDB_SCHEMA)
    try:
        response = client.models.generate_content(model=MODEL, contents=prompt, config=types.GenerateContentConfig(system_instruction=PROMPTS['stage1_system'], temperature=TEMPERATURE, max_output_tokens=OPTIONS['stage1_max_output_tokens']))
        answer = (response.text or '').strip()
        if '```json' in answer:
            answer = answer.split('```json')[1].split('```')[0].strip()
        elif '```' in answer:
            answer = answer.split('```')[1].split('```')[0].strip()
        result = json.loads(answer)
        if not result.get('feature_type') or not result.get('sparql_query'):
            return None
        return result
    except json.JSONDecodeError as e:
        return None
    except Exception as e:
        return None


def generate_parameters_with_retrieved_data_gemini37_flash_llm_graph(query_text: str, feature_info: Dict, graph_data: List[Dict], temperature: float=0.0) -> Dict:
    if not graph_data:
        prompt = PROMPTS['answer_user_fallback'].format(query_text=query_text)
    else:
        graph_context = 'I found the following similar machining cases in the database:\n\n'
        for i, op in enumerate(graph_data[:5], 1):
            graph_context += f"{i}. {op['operation_type']}:\n"
            graph_context += f"   - Tool: {op['tool_diameter']}mm\n"
            graph_context += f"   - Feed: {op['feed']} mm/min\n"
            graph_context += f"   - RPM: {op['rpm']}\n"
            if op['stepover']:
                graph_context += f"   - Stepover: {op['stepover']}mm\n"
            if op['stepdown']:
                graph_context += f"   - Stepdown: {op['stepdown']}mm\n"
            graph_context += '\n'
        prompt = PROMPTS['answer_user_context'].format(query_text=query_text, graph_context=graph_context)
    try:
        start_time = time.time()
        response = client.models.generate_content(model=MODEL, contents=prompt, config=types.GenerateContentConfig(system_instruction=PROMPTS['answer_system'], temperature=TEMPERATURE, max_output_tokens=OPTIONS['answer_max_output_tokens']))
        answer = (response.text or '').strip()
        latency = time.time() - start_time
        usage = getattr(response, 'usage_metadata', None)
        total_tokens = 0
        if usage is not None:
            total_tokens = getattr(usage, 'total_token_count', None) or getattr(usage, 'total_tokens', None) or 0
        return {'success': True, 'response': answer, 'tokens': int(total_tokens or 0), 'latency': latency, 'feature_info': feature_info, 'graph_data_count': len(graph_data)}
    except Exception as e:
        return {'success': False, 'error': str(e), 'feature_info': feature_info, 'graph_data_count': len(graph_data)}


def evaluate_single_query_gemini37_flash_llm_graph(query_data: Dict, temperature: float=0.0) -> Dict:
    query_id = query_data.get('id')
    query_text = query_data.get('query')
    result = {'query_id': query_id, 'query': query_text, 'success': False}
    gt_ops = get_ground_truth_from_graphdb_gpt4o_llm_graph(query_data)
    if gt_ops is None or len(gt_ops) == 0:
        result['error'] = 'No ground truth available'
        return result
    sparql_result = generate_sparql_with_llm_gemini37_flash_llm_graph(query_text)
    if not sparql_result:
        result['error'] = 'SPARQL generation failed'
        return result
    feature_info = sparql_result.get('extracted_dimensions', {})
    feature_type = sparql_result.get('feature_type')
    sparql_query = sparql_result.get('sparql_query')
    graph_data = execute_sparql(sparql_query)
    if graph_data:
        for i, op in enumerate(graph_data[:3], 1):
            pass
    else:
        pass
    generation_result = generate_parameters_with_retrieved_data_gemini37_flash_llm_graph(query_text, feature_info, graph_data, temperature)
    if not generation_result.get('success'):
        result['error'] = generation_result.get('error', 'Unknown error')
        return result
    llm_response = generation_result['response']
    parsed_params = parse_generated_parameters(llm_response)
    pred_ops = parsed_params.get('operations', [])
    if not pred_ops:
        result['error'] = 'Parsing failed'
        return result
    else:
        for op in pred_ops:
            pass
    tolerance_scores = tolerance_evaluation_gpt4o_llm_graph(pred_ops, gt_ops)
    categorical_scores = categorical_evaluation_gpt4o_llm_graph(pred_ops, gt_ops, query_data)
    hallucination_check = check_hallucination_gpt4o_llm_graph(pred_ops, gt_ops)
    result.update({'success': True, 'feature_info': feature_info, 'sparql_query': sparql_query, 'graph_data_count': len(graph_data), 'ground_truth': gt_ops, 'prediction': pred_ops, 'gpt_answer': llm_response, 'tokens': generation_result['tokens'], 'latency': generation_result['latency'], 'tolerance_scores': tolerance_scores, 'categorical_scores': categorical_scores, 'hallucination': hallucination_check})
    return result


def gemini_total_tokens(response) -> int:
    usage = getattr(response, 'usage_metadata', None)
    if usage is None:
        return 0
    for attr in ('total_token_count', 'total_tokens'):
        value = getattr(usage, attr, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    prompt_tokens = getattr(usage, 'prompt_token_count', None) or getattr(usage, 'input_token_count', None) or 0
    candidate_tokens = getattr(usage, 'candidates_token_count', None) or getattr(usage, 'output_token_count', None) or 0
    thoughts_tokens = getattr(usage, 'thoughts_token_count', None) or 0
    try:
        return int(prompt_tokens) + int(candidate_tokens) + int(thoughts_tokens)
    except (TypeError, ValueError):
        return 0


def understand_query_with_llm_gemini37_flash_llm_template_graph(query_text: str) -> Dict:
    prompt = PROMPTS['stage1_user'].format(query_text=query_text)
    start = time.perf_counter()
    try:
        response = client.models.generate_content(model=MODEL, contents=prompt, config=types.GenerateContentConfig(system_instruction=PROMPTS['stage1_system'], temperature=TEMPERATURE, max_output_tokens=OPTIONS['stage1_max_output_tokens'], response_mime_type=OPTIONS['stage1_response_mime_type']))
        latency = time.perf_counter() - start
        answer = (response.text or '').strip()
        normalized_json = normalize_stage1_json_text(answer)
        info = json.loads(normalized_json)
        allowed = {'Through_Hole', 'Blind_Hole', 'Rectangular_Pocket', 'Circular_End_Pocket'}
        if info.get('feature_type') not in allowed:
            return {'success': False, 'error': f"invalid_feature_type:{info.get('feature_type')}", 'raw_response': answer, 'latency': latency, 'tokens': gemini_total_tokens(response)}
        for key in ('diameter', 'depth', 'sizeX', 'sizeY'):
            value = info.get(key)
            if value is not None:
                try:
                    info[key] = float(value)
                except (TypeError, ValueError):
                    info[key] = None
        return {'success': True, 'feature_info': info, 'raw_response': answer, 'latency': latency, 'tokens': gemini_total_tokens(response)}
    except Exception as e:
        return {'success': False, 'error': str(e), 'raw_response': '', 'latency': time.perf_counter() - start, 'tokens': 0}


def run_gemini_structured(prompt: str) -> Dict:
    start = time.perf_counter()
    try:
        response = client.models.generate_content(model=MODEL, contents=prompt, config=types.GenerateContentConfig(system_instruction=PROMPTS['answer_system'], temperature=TEMPERATURE, max_output_tokens=OPTIONS['answer_max_output_tokens']))
        total_tokens = gemini_total_tokens(response)
        return {'success': True, 'answer': response.text or '', 'latency': time.perf_counter() - start, 'tokens': total_tokens, 'finish_reason': None}
    except Exception as e:
        return {'success': False, 'answer': '', 'latency': time.perf_counter() - start, 'tokens': 0, 'finish_reason': None, 'error': str(e)}


def evaluate_single_gemini37_flash_llm_template_graph(query_info: Dict, pass_idx: int) -> Dict:
    query_id = query_info.get('id', '')
    query_text = query_info.get('query', '')
    record = {'id': query_id, 'base_id': query_info.get('base_id'), 'feature_name': query_info.get('feature_name'), 'variant': query_info.get('variant'), 'difficulty': query_info.get('difficulty'), 'feature_type': query_info.get('feature_type'), 'query': query_text, 'status': 'started', 'pass': pass_idx, 'temperature': TEMPERATURE, 'model': MODEL, 'method': 'Gemini 3.7 Flash + GraphDB + Structured Template', 'feature_info': None, 'retrieved_feature': None, 'retrieved_operations': [], 'retrieval_target_hit': False, 'ground_truth': [], 'prediction': [], 'gpt_answer': '', 'stage1_raw_response': '', 'stage2_sparql': '', 'structured_prompt': '', 'stage1_latency': 0.0, 'stage2_latency': 0.0, 'stage3_latency': 0.0, 'total_latency': 0.0, 'stage1_tokens': 0, 'stage3_tokens': 0, 'total_tokens': 0, 'tolerance_scores': zero_tolerance_scores(), 'categorical_scores': zero_categorical_scores(), 'hallucination': empty_hallucination(), 'error': None}
    total_start = time.perf_counter()
    gt_ops = get_ground_truth_exact(query_info)
    if not gt_ops:
        record['status'] = 'gt_failure'
        record['error'] = 'Exact ground truth could not be retrieved.'
        record['total_latency'] = time.perf_counter() - total_start
        return record
    record['ground_truth'] = gt_ops
    stage1 = understand_query_with_llm_gemini37_flash_llm_template_graph(query_text)
    record['stage1_latency'] = stage1.get('latency', 0.0)
    record['stage1_tokens'] = stage1.get('tokens', 0)
    record['stage1_raw_response'] = stage1.get('raw_response', '')
    if not stage1.get('success'):
        record['status'] = 'stage1_failure'
        record['error'] = stage1.get('error')
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    feature_info = stage1['feature_info']
    record['feature_info'] = feature_info
    stage2 = query_graphdb_template(feature_info)
    record['stage2_latency'] = stage2.get('latency', 0.0)
    record['stage2_sparql'] = stage2.get('sparql', '')
    record['retrieved_feature'] = stage2.get('retrieved_feature')
    record['retrieved_operations'] = stage2.get('operations', [])
    record['retrieval_target_hit'] = bool(record['retrieved_feature']) and record['retrieved_feature'] == query_info.get('feature_name')
    if not stage2.get('success'):
        record['status'] = 'retrieval_failure'
        record['error'] = stage2.get('error')
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    retrieved_ops = stage2['operations']
    prompt = create_structured_prompt(query_text, retrieved_ops)
    record['structured_prompt'] = prompt
    if not prompt:
        record['status'] = 'prompt_failure'
        record['error'] = 'Structured prompt could not be created.'
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    stage3 = run_gemini_structured(prompt)
    record['stage3_latency'] = stage3.get('latency', 0.0)
    record['stage3_tokens'] = stage3.get('tokens', 0)
    record['total_tokens'] = record['stage1_tokens'] + record['stage3_tokens']
    record['gpt_answer'] = stage3.get('answer', '')
    if not stage3.get('success'):
        record['status'] = 'stage3_failure'
        record['error'] = stage3.get('error')
        record['total_latency'] = time.perf_counter() - total_start
        return record
    pred_ops = parse_llm_answer_gpt4o_llm_template_graph(record['gpt_answer'])
    record['prediction'] = pred_ops
    if not pred_ops:
        record['status'] = 'parse_failure'
        record['error'] = 'No valid operations parsed from Stage 3 response.'
        record['total_latency'] = time.perf_counter() - total_start
        return record
    record['tolerance_scores'] = tolerance_evaluation_gpt4o_llm_template_graph(pred_ops, gt_ops)
    record['categorical_scores'] = categorical_evaluation_gpt4o_llm_template_graph(pred_ops, gt_ops, query_info)
    record['hallucination'] = check_hallucination_gpt4o_llm_template_graph(pred_ops, gt_ops)
    record['status'] = 'ok'
    record['total_latency'] = time.perf_counter() - total_start
    return record


def run_llama(query_text):
    if 'model' not in globals() or 'tokenizer' not in globals():
        raise RuntimeError('model/tokenizer are not loaded. Run the Llama loading cells first.')
    system_prompt = PROMPTS['answer_system']
    prompt = PROMPTS['answer_user'].format(query_text=query_text)
    messages = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': prompt}]
    start_time = time.time()
    try:
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt')
        input_device = model.get_input_embeddings().weight.device
        inputs = inputs.to(input_device)
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=OPTIONS['answer_max_new_tokens'], do_sample=OPTIONS['do_sample'], pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=OPTIONS['use_cache'])
        input_len = inputs['input_ids'].shape[-1]
        generated = outputs[0][input_len:]
        answer = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        input_tokens = int(inputs['input_ids'].numel())
        output_tokens = int(generated.numel())
        return {'answer': answer, 'latency': time.time() - start_time, 'tokens': input_tokens + output_tokens, 'input_tokens': input_tokens, 'output_tokens': output_tokens}
    except Exception as e:
        return None


def evaluate_query_llama31_70b_llm_only(q):
    meta = {k: q.get(k) for k in ['id', 'base_id', 'feature_name', 'variant', 'difficulty', 'feature_type', 'query']}
    gt = get_ground_truth_from_graphdb(q)
    if not gt:
        return {**meta, 'status': 'gt_failure', 'ground_truth': gt or [], 'prediction': [], 'gpt_answer': '', 'latency': 0.0, 'tokens': 0, **zero_scores()}
    gr = run_llama(q['query'])
    if gr is None:
        return {**meta, 'status': 'llm_failure', 'ground_truth': gt, 'prediction': [], 'gpt_answer': '', 'latency': 0.0, 'tokens': 0, **zero_scores()}
    pred = parse_llm_answer_gpt5_llm_only(gr['answer'])
    if not pred:
        return {**meta, 'status': 'parse_failure', 'ground_truth': gt, 'prediction': [], 'gpt_answer': gr['answer'], 'latency': gr['latency'], 'tokens': gr['tokens'], **zero_scores()}
    return {**meta, 'status': 'ok', 'ground_truth': gt, 'prediction': pred, 'gpt_answer': gr['answer'], 'latency': gr['latency'], 'tokens': gr['tokens'], 'tolerance_scores': tolerance_evaluation(pred, gt), 'categorical_scores': categorical_evaluation(pred, gt, q), 'hallucination': check_hallucination(pred, gt)}


def _sync_cuda():
    if torch.cuda.is_available():
        for dev in range(torch.cuda.device_count()):
            try:
                torch.cuda.synchronize(dev)
            except Exception:
                pass


def _check_local_llama():
    if 'model' not in globals() or 'tokenizer' not in globals():
        raise RuntimeError('Local model and tokenizer are not loaded.')


def _local_llama_generate(messages, max_new_tokens=1500):
    _check_local_llama()
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt')
    input_device = model.get_input_embeddings().weight.device
    inputs = inputs.to(input_device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=OPTIONS['do_sample'], pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=OPTIONS['use_cache'])
    input_len = inputs['input_ids'].shape[-1]
    generated = outputs[0][input_len:]
    answer = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    input_tokens = int(inputs['input_ids'].numel())
    output_tokens = int(generated.numel())
    return {'text': answer, 'input_tokens': input_tokens, 'output_tokens': output_tokens, 'total_tokens': input_tokens + output_tokens}


def generate_sparql_with_llm_llama31_70b_llm_graph(query_text: str) -> Dict:
    prompt = PROMPTS['stage1_user'].format(query_text=query_text, GRAPHDB_SCHEMA=GRAPHDB_SCHEMA)
    try:
        generation = _local_llama_generate([{'role': 'system', 'content': PROMPTS['stage1_system']}, {'role': 'user', 'content': prompt}], max_new_tokens=OPTIONS['stage1_max_new_tokens'])
        answer = generation['text'].strip()
        if '```json' in answer:
            answer = answer.split('```json', 1)[1].split('```', 1)[0].strip()
        elif '```' in answer:
            answer = answer.split('```', 1)[1].split('```', 1)[0].strip()
        if not answer.startswith('{'):
            first = answer.find('{')
            last = answer.rfind('}')
            if first != -1 and last != -1 and (last > first):
                answer = answer[first:last + 1]
        result = json.loads(answer)
        if not result.get('feature_type') or not result.get('sparql_query'):
            return None
        result['_stage1_tokens'] = generation['total_tokens']
        return result
    except json.JSONDecodeError as e:
        return None
    except Exception as e:
        return None


def generate_parameters_with_retrieved_data_llama31_70b_llm_graph(query_text: str, feature_info: Dict, graph_data: List[Dict], temperature=None) -> Dict:
    if not graph_data:
        prompt = PROMPTS['answer_user_fallback'].format(query_text=query_text)
    else:
        graph_context = 'I found the following similar machining cases in the database:\\n\\n'
        for i, op in enumerate(graph_data[:5], 1):
            graph_context += f"{i}. {op['operation_type']}:\\n"
            graph_context += f"   - Tool: {op['tool_diameter']}mm\\n"
            graph_context += f"   - Feed: {op['feed']} mm/min\\n"
            graph_context += f"   - RPM: {op['rpm']}\\n"
            if op['stepover']:
                graph_context += f"   - Stepover: {op['stepover']}mm\\n"
            if op['stepdown']:
                graph_context += f"   - Stepdown: {op['stepdown']}mm\\n"
            graph_context += '\\n'
        prompt = PROMPTS['answer_user_context'].format(query_text=query_text, graph_context=graph_context)
    try:
        start_time = time.time()
        generation = _local_llama_generate([{'role': 'system', 'content': PROMPTS['answer_system']}, {'role': 'user', 'content': prompt}], max_new_tokens=OPTIONS['answer_max_new_tokens'])
        answer = generation['text'].strip()
        latency = time.time() - start_time
        return {'success': True, 'response': answer, 'tokens': generation['total_tokens'], 'input_tokens': generation['input_tokens'], 'output_tokens': generation['output_tokens'], 'latency': latency, 'feature_info': feature_info, 'graph_data_count': len(graph_data)}
    except Exception as e:
        return {'success': False, 'error': str(e), 'feature_info': feature_info, 'graph_data_count': len(graph_data)}


def evaluate_single_query_llama31_70b_llm_graph(query_data: Dict, temperature: float=0.0) -> Dict:
    _sync_cuda()
    query_start = time.perf_counter()
    query_id = query_data.get('id')
    query_text = query_data.get('query')
    result = {'query_id': query_id, 'query': query_text, 'success': False}
    gt_ops = get_ground_truth_from_graphdb_gpt4o_llm_graph(query_data)
    if gt_ops is None or len(gt_ops) == 0:
        result['error'] = 'No ground truth available'
        return result
    _sync_cuda()
    stage1_start = time.perf_counter()
    sparql_result = generate_sparql_with_llm_llama31_70b_llm_graph(query_text)
    _sync_cuda()
    stage1_latency = time.perf_counter() - stage1_start
    if not sparql_result:
        result['error'] = 'SPARQL generation failed'
        result['stage1_latency'] = stage1_latency
        result['query_total_latency'] = time.perf_counter() - query_start
        return result
    feature_info = sparql_result.get('extracted_dimensions', {})
    feature_type = sparql_result.get('feature_type')
    sparql_query = sparql_result.get('sparql_query')
    stage2_start = time.perf_counter()
    graph_data = execute_sparql(sparql_query)
    stage2_latency = time.perf_counter() - stage2_start
    if graph_data:
        for i, op in enumerate(graph_data[:3], 1):
            pass
    else:
        pass
    _sync_cuda()
    stage3_start = time.perf_counter()
    generation_result = generate_parameters_with_retrieved_data_llama31_70b_llm_graph(query_text, feature_info, graph_data, temperature)
    _sync_cuda()
    stage3_call_latency = time.perf_counter() - stage3_start
    if not generation_result.get('success'):
        result['error'] = generation_result.get('error', 'Unknown error')
        result['stage1_latency'] = stage1_latency
        result['stage2_latency'] = stage2_latency
        result['stage3_latency'] = stage3_call_latency
        result['query_total_latency'] = time.perf_counter() - query_start
        return result
    llm_response = generation_result['response']
    parsed_params = parse_generated_parameters(llm_response)
    pred_ops = parsed_params.get('operations', [])
    if not pred_ops:
        result['error'] = 'Parsing failed'
        result['stage1_latency'] = stage1_latency
        result['stage2_latency'] = stage2_latency
        result['stage3_latency'] = stage3_call_latency
        result['query_total_latency'] = time.perf_counter() - query_start
        return result
    else:
        for op in pred_ops:
            pass
    tolerance_scores = tolerance_evaluation_gpt4o_llm_graph(pred_ops, gt_ops)
    categorical_scores = categorical_evaluation_gpt4o_llm_graph(pred_ops, gt_ops, query_data)
    hallucination_check = check_hallucination_gpt4o_llm_graph(pred_ops, gt_ops)
    result.update({'success': True, 'feature_info': feature_info, 'sparql_query': sparql_query, 'stage1_tokens': sparql_result.get('_stage1_tokens', 0), 'graph_data_count': len(graph_data), 'ground_truth': gt_ops, 'prediction': pred_ops, 'gpt_answer': llm_response, 'tokens': generation_result['tokens'], 'latency': generation_result['latency'], 'stage1_latency': stage1_latency, 'stage2_latency': stage2_latency, 'stage3_latency': stage3_call_latency, 'query_total_latency': time.perf_counter() - query_start, 'tolerance_scores': tolerance_scores, 'categorical_scores': categorical_scores, 'hallucination': hallucination_check})
    return result


def _model_input_device():
    try:
        dev = model.get_input_embeddings().weight.device
        if str(dev) != 'meta':
            return dev
    except Exception:
        pass
    for p in model.parameters():
        if str(p.device) != 'meta':
            return p.device
    raise RuntimeError('Could not determine a valid model input device.')


def _local_llama_generate_llama31_70b_llm_template_graph(user_prompt: str, system_prompt: str, max_new_tokens: int) -> Dict:
    messages = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_prompt}]
    device = _model_input_device()
    encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors='pt', return_dict=True)
    encoded = {k: v.to(device) if hasattr(v, 'to') else v for k, v in encoded.items()}
    input_ids = encoded['input_ids']
    input_tokens = int(input_ids.shape[-1])
    generation_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=OPTIONS['do_sample'], use_cache=OPTIONS['use_cache'])
    if getattr(tokenizer, 'pad_token_id', None) is not None:
        generation_kwargs['pad_token_id'] = tokenizer.pad_token_id
    elif getattr(tokenizer, 'eos_token_id', None) is not None:
        generation_kwargs['pad_token_id'] = tokenizer.eos_token_id
    if getattr(tokenizer, 'eos_token_id', None) is not None:
        generation_kwargs['eos_token_id'] = tokenizer.eos_token_id
    start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(**encoded, **generation_kwargs)
    latency = time.perf_counter() - start
    generated_ids = output_ids[0, input_ids.shape[-1]:]
    output_tokens = int(generated_ids.shape[-1])
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return {'answer': answer, 'latency': latency, 'input_tokens': input_tokens, 'output_tokens': output_tokens, 'total_tokens': input_tokens + output_tokens}


def understand_query_with_llm_llama31_70b_llm_template_graph(query_text: str) -> Dict:
    prompt = PROMPTS['stage1_user'].format(query_text=query_text)
    try:
        generation = _local_llama_generate_llama31_70b_llm_template_graph(user_prompt=prompt, system_prompt=PROMPTS['stage1_system'], max_new_tokens=OPTIONS['stage1_max_new_tokens'])
        answer = generation['answer'].strip()
        normalized_json = normalize_stage1_json_text(answer)
        info = json.loads(normalized_json)
        allowed = {'Through_Hole', 'Blind_Hole', 'Rectangular_Pocket', 'Circular_End_Pocket'}
        if info.get('feature_type') not in allowed:
            return {'success': False, 'error': f"invalid_feature_type:{info.get('feature_type')}", 'raw_response': answer, 'latency': generation['latency'], 'tokens': generation['total_tokens']}
        for key in ('diameter', 'depth', 'sizeX', 'sizeY'):
            value = info.get(key)
            if value is not None:
                try:
                    info[key] = float(value)
                except (TypeError, ValueError):
                    info[key] = None
        return {'success': True, 'feature_info': info, 'raw_response': answer, 'latency': generation['latency'], 'tokens': generation['total_tokens']}
    except Exception as e:
        return {'success': False, 'error': str(e), 'raw_response': '', 'latency': 0.0, 'tokens': 0}


def run_llama_structured(prompt: str) -> Dict:
    try:
        generation = _local_llama_generate_llama31_70b_llm_template_graph(user_prompt=prompt, system_prompt=PROMPTS['answer_system'], max_new_tokens=OPTIONS['answer_max_new_tokens'])
        return {'success': True, 'answer': generation['answer'], 'latency': generation['latency'], 'tokens': generation['total_tokens'], 'finish_reason': None}
    except Exception as e:
        return {'success': False, 'answer': '', 'latency': 0.0, 'tokens': 0, 'finish_reason': None, 'error': str(e)}


def evaluate_single_llama31_70b_llm_template_graph(query_info: Dict, pass_idx: int) -> Dict:
    query_id = query_info.get('id', '')
    query_text = query_info.get('query', '')
    record = {'id': query_id, 'base_id': query_info.get('base_id'), 'feature_name': query_info.get('feature_name'), 'variant': query_info.get('variant'), 'difficulty': query_info.get('difficulty'), 'feature_type': query_info.get('feature_type'), 'query': query_text, 'status': 'started', 'pass': pass_idx, 'temperature': TEMPERATURE, 'model': MODEL, 'method': 'Llama 3.1 70B + GraphDB + Structured Template', 'feature_info': None, 'retrieved_feature': None, 'retrieved_operations': [], 'retrieval_target_hit': False, 'ground_truth': [], 'prediction': [], 'gpt_answer': '', 'stage1_raw_response': '', 'stage2_sparql': '', 'structured_prompt': '', 'stage1_latency': 0.0, 'stage2_latency': 0.0, 'stage3_latency': 0.0, 'total_latency': 0.0, 'stage1_tokens': 0, 'stage3_tokens': 0, 'total_tokens': 0, 'tolerance_scores': zero_tolerance_scores(), 'categorical_scores': zero_categorical_scores(), 'hallucination': empty_hallucination(), 'error': None}
    total_start = time.perf_counter()
    gt_ops = get_ground_truth_exact(query_info)
    if not gt_ops:
        record['status'] = 'gt_failure'
        record['error'] = 'Exact ground truth could not be retrieved.'
        record['total_latency'] = time.perf_counter() - total_start
        return record
    record['ground_truth'] = gt_ops
    stage1 = understand_query_with_llm_llama31_70b_llm_template_graph(query_text)
    record['stage1_latency'] = stage1.get('latency', 0.0)
    record['stage1_tokens'] = stage1.get('tokens', 0)
    record['stage1_raw_response'] = stage1.get('raw_response', '')
    if not stage1.get('success'):
        record['status'] = 'stage1_failure'
        record['error'] = stage1.get('error')
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    feature_info = stage1['feature_info']
    record['feature_info'] = feature_info
    stage2 = query_graphdb_template(feature_info)
    record['stage2_latency'] = stage2.get('latency', 0.0)
    record['stage2_sparql'] = stage2.get('sparql', '')
    record['retrieved_feature'] = stage2.get('retrieved_feature')
    record['retrieved_operations'] = stage2.get('operations', [])
    record['retrieval_target_hit'] = bool(record['retrieved_feature']) and record['retrieved_feature'] == query_info.get('feature_name')
    if not stage2.get('success'):
        record['status'] = 'retrieval_failure'
        record['error'] = stage2.get('error')
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    retrieved_ops = stage2['operations']
    prompt = create_structured_prompt(query_text, retrieved_ops)
    record['structured_prompt'] = prompt
    if not prompt:
        record['status'] = 'prompt_failure'
        record['error'] = 'Structured prompt could not be created.'
        record['total_tokens'] = record['stage1_tokens']
        record['total_latency'] = time.perf_counter() - total_start
        return record
    stage3 = run_llama_structured(prompt)
    record['stage3_latency'] = stage3.get('latency', 0.0)
    record['stage3_tokens'] = stage3.get('tokens', 0)
    record['total_tokens'] = record['stage1_tokens'] + record['stage3_tokens']
    record['gpt_answer'] = stage3.get('answer', '')
    if not stage3.get('success'):
        record['status'] = 'stage3_failure'
        record['error'] = stage3.get('error')
        record['total_latency'] = time.perf_counter() - total_start
        return record
    pred_ops = parse_llm_answer_gpt4o_llm_template_graph(record['gpt_answer'])
    record['prediction'] = pred_ops
    if not pred_ops:
        record['status'] = 'parse_failure'
        record['error'] = 'No valid operations parsed from Stage 3 response.'
        record['total_latency'] = time.perf_counter() - total_start
        return record
    record['tolerance_scores'] = tolerance_evaluation_gpt4o_llm_template_graph(pred_ops, gt_ops)
    record['categorical_scores'] = categorical_evaluation_gpt4o_llm_template_graph(pred_ops, gt_ops, query_info)
    record['hallucination'] = check_hallucination_gpt4o_llm_template_graph(pred_ops, gt_ops)
    record['status'] = 'ok'
    record['total_latency'] = time.perf_counter() - total_start
    return record

ROUTES = {
    ('gpt4o', 'llm_only'): (evaluate_query, tolerance_evaluation, categorical_evaluation, parse_llm_answer),
    ('gpt4o', 'llm_graph'): (evaluate_single_query, tolerance_evaluation_gpt4o_llm_graph, categorical_evaluation_gpt4o_llm_graph, parse_generated_parameters),
    ('gpt4o', 'llm_template_graph'): (evaluate_single, tolerance_evaluation_gpt4o_llm_template_graph, categorical_evaluation_gpt4o_llm_template_graph, parse_llm_answer_gpt4o_llm_template_graph),
    ('gpt5', 'llm_only'): (evaluate_query_gpt5_llm_only, tolerance_evaluation, categorical_evaluation, parse_llm_answer_gpt5_llm_only),
    ('gpt5', 'llm_graph'): (evaluate_single_query_gpt5_llm_graph, tolerance_evaluation_gpt4o_llm_graph, categorical_evaluation_gpt4o_llm_graph, parse_generated_parameters),
    ('gpt5', 'llm_template_graph'): (evaluate_single_gpt5_llm_template_graph, tolerance_evaluation_gpt4o_llm_template_graph, categorical_evaluation_gpt4o_llm_template_graph, parse_llm_answer_gpt4o_llm_template_graph),
    ('claude_sonnet45', 'llm_only'): (evaluate_query_claude_sonnet45_llm_only, tolerance_evaluation, categorical_evaluation, parse_llm_answer_gpt5_llm_only),
    ('claude_sonnet45', 'llm_graph'): (evaluate_single_query_claude_sonnet45_llm_graph, tolerance_evaluation_gpt4o_llm_graph, categorical_evaluation_gpt4o_llm_graph, parse_generated_parameters),
    ('claude_sonnet45', 'llm_template_graph'): (evaluate_single_claude_sonnet45_llm_template_graph, tolerance_evaluation_gpt4o_llm_template_graph, categorical_evaluation_gpt4o_llm_template_graph, parse_llm_answer_gpt4o_llm_template_graph),
    ('gemini37_flash', 'llm_only'): (evaluate_query_gemini37_flash_llm_only, tolerance_evaluation, categorical_evaluation, parse_llm_answer_gpt5_llm_only),
    ('gemini37_flash', 'llm_graph'): (evaluate_single_query_gemini37_flash_llm_graph, tolerance_evaluation_gpt4o_llm_graph, categorical_evaluation_gpt4o_llm_graph, parse_generated_parameters),
    ('gemini37_flash', 'llm_template_graph'): (evaluate_single_gemini37_flash_llm_template_graph, tolerance_evaluation_gpt4o_llm_template_graph, categorical_evaluation_gpt4o_llm_template_graph, parse_llm_answer_gpt4o_llm_template_graph),
    ('llama31_70b', 'llm_only'): (evaluate_query_llama31_70b_llm_only, tolerance_evaluation, categorical_evaluation, parse_llm_answer_gpt5_llm_only),
    ('llama31_70b', 'llm_graph'): (evaluate_single_query_llama31_70b_llm_graph, tolerance_evaluation_gpt4o_llm_graph, categorical_evaluation_gpt4o_llm_graph, parse_generated_parameters),
    ('llama31_70b', 'llm_template_graph'): (evaluate_single_llama31_70b_llm_template_graph, tolerance_evaluation_gpt4o_llm_template_graph, categorical_evaluation_gpt4o_llm_template_graph, parse_llm_answer_gpt4o_llm_template_graph),
}


def benchmark():
    rows = json.loads((ROOT / "benchmarks/knowledge_retrieval/knowledge_retrieval.json").read_bytes())
    result = {q["id"]: q for q in rows}
    if len(result) != 200 or len(rows) != 200:
        raise ValueError("Expected 200 unique request IDs")
    for q in rows:
        if not q["query"] or not q["feature_name"] or not q["expected"]:
            raise ValueError(q["id"])
        for c in CONFIGURATIONS:
            ops = q["ground_truth"][c]
            if not ops:
                raise ValueError(q["id"])
            for op in ops:
                if not isinstance(op["operation_name"], str):
                    raise ValueError(q["id"])
                for k in ("tool_diameter", "feed", "rpm", "stepover", "stepdown"):
                    if not math.isfinite(op[k]):
                        raise ValueError(q["id"])
    return result


def parse_prediction(route, text):
    pred = route[3](text)
    return pred.get("operations", []) if isinstance(pred, dict) else pred


def replay(records, key, config, questions):
    route = configure(key, config)
    groups = {}
    seen = set()
    excluded = 0
    for x in records:
        if x.get("configuration", config) != config:
            continue
        if x.get("model_key", key) != key:
            raise ValueError("Model mismatch")
        idx = x.get("id") or x["query_id"]
        q = questions[idx]
        if x.get("query", q["query"]) != q["query"]:
            raise ValueError("Request mismatch: " + idx)
        run = int(x["pass"])
        if (run, idx) in seen:
            raise ValueError("Duplicate pass and request ID")
        seen.add((run, idx))
        scores = groups.setdefault(run, [])
        if config == "llm_graph" and x.get("success") is False:
            excluded += 1
            continue
        gt = q["ground_truth"][config]
        if x.get("ground_truth") and x["ground_truth"] != gt:
            raise ValueError("Ground truth mismatch: " + idx)
        if config != "llm_graph" and x.get("status", "ok") != "ok":
            scores.append((0.0, 0.0))
            continue
        pred = x["prediction"] if "prediction" in x else parse_prediction(route, x["gpt_answer"])
        scores.append((route[1](pred, gt)["total_score"], route[2](pred, gt, q)["total_score"]))
    if not groups or any(not a for a in groups.values()):
        raise ValueError("No evaluated records for one or more passes")
    sizes = {k: len(v) for k, v in sorted(groups.items())}
    result = dict(model=key, configuration=config, attempts=len(seen), excluded=excluded,
                  evaluated=sum(sizes.values()), per_pass=sizes,
                  complete=seen == {(i,q) for i in range(1, MODELS[key]["runs"]+1) for q in questions})
    for i, metric in enumerate(("parameter", "operation")):
        means = [statistics.mean(a[i] for a in groups[run]) * 100 for run in sizes]
        result[metric] = dict(pass_pct=means, mean_pct=statistics.mean(means),
                              sample_sd_pp=statistics.stdev(means) if len(means)>1 else None,
                              full_credit=sum(a[i]==1 for g in groups.values() for a in g))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--configuration", choices=CONFIGURATIONS+("all",), default="all")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true")
    action.add_argument("--offline", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.run and (not args.output or args.output.exists()):
        parser.error("Supply a new file with --output")
    if args.output and not args.run:
        parser.error("--output is only available with --run")
    questions = benchmark()
    configs = CONFIGURATIONS if args.configuration == "all" else (args.configuration,)
    key = args.model
    for c in configs:
        configure(key, c)
    if args.offline:
        text = args.offline.read_text("utf-8-sig")
        rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
        if len(configs)>1 and any("configuration" not in x for x in rows):
            parser.error("Specify one configuration for an untagged archive")
        for c in configs:
            print(json.dumps(replay(rows, key, c, questions)))
    elif args.run:
        prepare(key, args.configuration)
        with args.output.open("x", encoding="utf8") as out:
            for c in configs:
                run_one = configure(key, c)[0]
                records = []
                for run in range(1, MODELS[key]["runs"]+1):
                    for q in questions.values():
                        row = run_one(q,run) if c == "llm_template_graph" else run_one(q)
                        row.update({"pass":run, "id":q["id"], "configuration":c, "model_key":key})
                        if row.get("error"):
                            row["error"] = "Request failed"
                        print(json.dumps(row,ensure_ascii=False), file=out, flush=True)
                        records.append(row)
                        time.sleep(OPTIONS["delay_seconds"])
                print(json.dumps(replay(records, key, c, questions)))
    else:
        print(key, len(questions), "requests validated", ", ".join(configs))


if __name__ == "__main__":
    main()

