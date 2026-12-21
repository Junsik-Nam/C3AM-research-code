from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
from pathlib import Path
from statistics import mean, stdev, pstdev
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = json.loads((HERE / "model_config.json").read_bytes())
PROMPT = json.loads((ROOT / "prompts/multihop/prompts.json").read_bytes())
SYSTEM_PROMPT = PROMPT["system"]
DEMOS = PROMPT["demonstrations"]
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def create_graphrag_prompt(question, hop_level, similar_examples):
    lines = [s.format(hop_level=hop_level) for s in PROMPT["header"]]
    for idx, item in enumerate(similar_examples, 1):
        lines.extend(s.format(idx=idx, question=item["question"],
                              sparql=item["ground_truth_sparql"].strip())
                     for s in PROMPT["example"])
    lines.extend(s.format(question=question) for s in PROMPT["footer"])
    return "\n".join(lines)


def connect(key):
    global SPARQLWrapper, GRAPHDB_ENDPOINT, GRAPHDB_USERNAME, GRAPHDB_PASSWORD, SPARQL_JSON, client, types, torch, MODEL_PATH
    global AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TOKENIZER, LLAMA_MODEL
    from SPARQLWrapper import SPARQLWrapper, JSON as SPARQL_JSON
    GRAPHDB_ENDPOINT = os.environ["GRAPHDB_ENDPOINT"]
    GRAPHDB_USERNAME = os.getenv("GRAPHDB_USERNAME")
    GRAPHDB_PASSWORD = os.environ["GRAPHDB_PASSWORD"] if GRAPHDB_USERNAME else None
    if key in ("gpt4o", "gpt5"):
        from openai import OpenAI
        client = OpenAI()
    elif key == "claude_sonnet45":
        from anthropic import Anthropic
        client = Anthropic()
    elif key == "gemini37_flash":
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    else:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        MODEL_PATH = os.environ["LLAMA_MODEL_PATH"]
        TOKENIZER, LLAMA_MODEL = load_llama_model()


def tokenize(text: str) -> set:
    return set(TOKEN_RE.findall((text or '').lower()))


def retrieve_similar_examples(question: str, demo_pool: List[Dict], hop_level: int, top_k: int=3) -> List[Dict]:
    """
    Retrieve ONLY from the separate demonstration pool.
    Prefer demonstrations from the same hop level.
    """
    q_tokens = tokenize(question)
    candidates = [d for d in demo_pool if d.get('hop_level') == hop_level]
    if not candidates:
        candidates = demo_pool
    scored = []
    for d in candidates:
        d_tokens = tokenize(d.get('question', ''))
        union = q_tokens | d_tokens
        score = len(q_tokens & d_tokens) / len(union) if union else 0.0
        scored.append((score, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored[:top_k]]


def query_gpt4o(question: str, hop_level: int, similar_examples: List[Dict]) -> Dict:
    user_prompt = create_graphrag_prompt(question=question, hop_level=hop_level, similar_examples=similar_examples)
    start = time.perf_counter()
    try:
        response = client.chat.completions.create(model=MODEL, messages=[{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': user_prompt}], temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
        latency = time.perf_counter() - start
        text = (response.choices[0].message.content or '').strip()
        if '```sparql' in text:
            text = text.split('```sparql', 1)[1].split('```', 1)[0].strip()
        elif '```' in text:
            text = text.split('```', 1)[1].split('```', 1)[0].strip()
        usage = response.usage
        return {'success': True, 'generated_sparql': text, 'latency': latency, 'tokens': int(getattr(usage, 'total_tokens', 0) or 0), 'prompt_tokens': int(getattr(usage, 'prompt_tokens', 0) or 0), 'completion_tokens': int(getattr(usage, 'completion_tokens', 0) or 0), 'error': None}
    except Exception as e:
        return {'success': False, 'generated_sparql': '', 'latency': time.perf_counter() - start, 'tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'error': str(e)}


def execute_sparql(query: str) -> Tuple[Optional[Dict], Optional[str]]:
    try:
        sparql = SPARQLWrapper(GRAPHDB_ENDPOINT)
        if GRAPHDB_USERNAME and GRAPHDB_PASSWORD:
            sparql.setCredentials(GRAPHDB_USERNAME, GRAPHDB_PASSWORD)
        sparql.setQuery(query)
        sparql.setReturnFormat(SPARQL_JSON)
        return (sparql.query().convert(), None)
    except Exception as e:
        return (None, str(e))


def _normalize_scalar(value: Any) -> Any:
    """
    Return a type-tagged canonical value so mixed numeric/string RDF values
    can always be sorted and compared safely.
    """
    if value is None:
        return ('none', '')
    s = str(value)
    try:
        return ('num', round(float(s), 8))
    except Exception:
        return ('str', s)


def normalize_sparql_results(results: Dict) -> Dict:
    """
    Normalize SELECT or ASK result into a comparison-friendly structure.
    Variable names are intentionally ignored for semantic comparison.
    """
    if not results:
        return {'type': 'EMPTY', 'rows': []}
    if 'boolean' in results:
        return {'type': 'ASK', 'value': bool(results['boolean'])}
    bindings = results.get('results', {}).get('bindings', [])
    rows = []
    for binding in bindings:
        vals = sorted((_normalize_scalar(v.get('value')) for v in binding.values()), key=lambda x: (x[0], str(x[1])))
        rows.append(tuple(vals))
    rows.sort(key=lambda x: str(x))
    return {'type': 'SELECT', 'rows': rows, 'row_count': len(rows)}


def semantic_results_match(generated: Dict, ground_truth: Dict) -> Tuple[bool, str]:
    """
    Execution-based semantic equivalence.

    Safeguards:
    - ASK is compared as Boolean.
    - Variable names are ignored.
    - Empty-vs-empty is NOT automatically considered correct.
      It is flagged as indeterminate because it can create false positives.
    """
    if generated['type'] != ground_truth['type']:
        return (False, 'result_type_mismatch')
    if generated['type'] == 'ASK':
        return (generated['value'] == ground_truth['value'], 'ask_boolean_compare')
    if generated['type'] == 'SELECT':
        g_rows = generated.get('rows', [])
        gt_rows = ground_truth.get('rows', [])
        if len(gt_rows) == 0:
            return (False, 'ground_truth_empty_indeterminate')
        return (g_rows == gt_rows, 'execution_result_compare')
    return (False, 'unsupported_result_type')


def evaluate_gpt4o(question_data: Dict, demo_pool: List[Dict], pass_idx: int) -> Dict:
    question = question_data['question']
    hop_level = int(question_data['hop_level'])
    record = {'id': question_data['id'], 'pass': pass_idx, 'hop_level': hop_level, 'difficulty': question_data.get('difficulty'), 'question': question, 'ground_truth_sparql': question_data['ground_truth_sparql'], 'method': 'GPT-4o + Prompt Template + GraphRAG', 'model': MODEL, 'temperature': TEMPERATURE, 'status': 'started', 'generated_sparql': '', 'syntax_correct': False, 'execution_success': False, 'semantic_correct': False, 'semantic_compare_mode': None, 'generated_error': None, 'ground_truth_error': None, 'generated_result_count': None, 'ground_truth_result_count': None, 'latency': 0.0, 'tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'retrieved_demo_ids': []}
    demos = retrieve_similar_examples(question=question, demo_pool=demo_pool, hop_level=hop_level, top_k=TOP_K)
    record['retrieved_demo_ids'] = [d['id'] for d in demos]
    model_result = query_gpt4o(question, hop_level, demos)
    record['latency'] = model_result['latency']
    record['tokens'] = model_result['tokens']
    record['prompt_tokens'] = model_result['prompt_tokens']
    record['completion_tokens'] = model_result['completion_tokens']
    if not model_result['success']:
        record['status'] = 'api_failure'
        record['generated_error'] = model_result['error']
        return record
    generated_sparql = model_result['generated_sparql']
    record['generated_sparql'] = generated_sparql
    gt_results_raw, gt_error = execute_sparql(question_data['ground_truth_sparql'])
    record['ground_truth_error'] = gt_error
    if gt_error is not None:
        record['status'] = 'ground_truth_failure'
        return record
    gen_results_raw, gen_error = execute_sparql(generated_sparql)
    record['generated_error'] = gen_error
    if gen_error is not None:
        record['status'] = 'syntax_failure'
        return record
    record['syntax_correct'] = True
    record['execution_success'] = True
    gen_norm = normalize_sparql_results(gen_results_raw)
    gt_norm = normalize_sparql_results(gt_results_raw)
    if gen_norm['type'] == 'SELECT':
        record['generated_result_count'] = gen_norm.get('row_count', 0)
    if gt_norm['type'] == 'SELECT':
        record['ground_truth_result_count'] = gt_norm.get('row_count', 0)
    semantic_ok, compare_mode = semantic_results_match(gen_norm, gt_norm)
    record['semantic_correct'] = semantic_ok
    record['semantic_compare_mode'] = compare_mode
    if compare_mode == 'ground_truth_empty_indeterminate':
        record['status'] = 'gt_empty'
    else:
        record['status'] = 'ok'
    return record


def validate_ground_truth_questions(questions: List[Dict]) -> None:
    """
    Before paid API calls, verify every GT query executes and returns non-empty
    SELECT results (or a valid ASK result if any are ever added).
    """
    print('\nValidating all ground-truth SPARQL queries before API calls...')
    errors = []
    empty = []
    for idx, q in enumerate(questions, 1):
        raw, err = execute_sparql(q['ground_truth_sparql'])
        if err is not None:
            errors.append((q['id'], err))
            continue
        norm = normalize_sparql_results(raw)
        if norm['type'] == 'SELECT' and norm.get('row_count', 0) == 0:
            empty.append(q['id'])
        if idx % 25 == 0:
            print(f'  validated {idx}/{len(questions)}')
    if errors:
        msg = '\n'.join((f'{qid}: {err}' for qid, err in errors[:10]))
        raise RuntimeError(f'{len(errors)} GT queries failed execution. First failures:\n{msg}')
    if empty:
        raise RuntimeError(f'{len(empty)} GT queries returned empty results. Fix/remove them before benchmarking. IDs: {empty[:20]}')
    print('Ground-truth validation: PASS (all execute, no empty SELECT results)')


def summarize_pass(pass_results: List[Dict], pass_idx: int) -> Dict:
    n = len(pass_results)
    syntax = sum((1 for r in pass_results if r['syntax_correct']))
    semantic = sum((1 for r in pass_results if r['semantic_correct']))
    hop_summary = {}
    for hop in (1, 2, 3):
        rows = [r for r in pass_results if r['hop_level'] == hop]
        hop_summary[str(hop)] = {'total': len(rows), 'syntax_correct': sum((1 for r in rows if r['syntax_correct'])), 'syntax_accuracy': sum((1 for r in rows if r['syntax_correct'])) / len(rows) if rows else 0.0, 'semantic_correct': sum((1 for r in rows if r['semantic_correct'])), 'semantic_accuracy': sum((1 for r in rows if r['semantic_correct'])) / len(rows) if rows else 0.0}
    return {'pass': pass_idx, 'total': n, 'syntax_correct': syntax, 'syntax_accuracy': syntax / n if n else 0.0, 'semantic_correct': semantic, 'semantic_accuracy': semantic / n if n else 0.0, 'avg_latency': mean([r['latency'] for r in pass_results]) if n else 0.0, 'total_tokens': sum((r['tokens'] for r in pass_results)), 'by_hop': hop_summary, 'status_counts': {status: sum((1 for r in pass_results if r['status'] == status)) for status in sorted(set((r['status'] for r in pass_results)))}}


def openai_usage(response):
    """Return total/input/output token counts from the Responses API."""
    usage = getattr(response, 'usage', None)
    if usage is None:
        return (0, 0, 0)
    input_tokens = getattr(usage, 'input_tokens', 0) or 0
    output_tokens = getattr(usage, 'output_tokens', 0) or 0
    total_tokens = getattr(usage, 'total_tokens', None)
    if total_tokens is None:
        total_tokens = int(input_tokens) + int(output_tokens)
    return (int(total_tokens or 0), int(input_tokens), int(output_tokens))


def query_gpt5(question: str, hop_level: int, similar_examples: List[Dict]) -> Dict:
    user_prompt = create_graphrag_prompt(question=question, hop_level=hop_level, similar_examples=similar_examples)
    start = time.perf_counter()
    try:
        response = client.responses.create(model=MODEL, instructions=SYSTEM_PROMPT, input=user_prompt, reasoning={'effort': REASONING_EFFORT}, max_output_tokens=MAX_OUTPUT_TOKENS)
        latency = time.perf_counter() - start
        generated = (response.output_text or '').strip()
        if '```sparql' in generated:
            generated = generated.split('```sparql', 1)[1].split('```', 1)[0].strip()
        elif '```' in generated:
            generated = generated.split('```', 1)[1].split('```', 1)[0].strip()
        total_tokens, prompt_tokens, completion_tokens = openai_usage(response)
        return {'success': True, 'generated_sparql': generated, 'latency': latency, 'tokens': total_tokens, 'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens, 'error': None}
    except Exception as e:
        return {'success': False, 'generated_sparql': '', 'latency': time.perf_counter() - start, 'tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'error': str(e)}


def evaluate_gpt5(question_data: Dict, demo_pool: List[Dict], pass_idx: int) -> Dict:
    question = question_data['question']
    hop_level = int(question_data['hop_level'])
    record = {'id': question_data['id'], 'pass': pass_idx, 'hop_level': hop_level, 'difficulty': question_data.get('difficulty'), 'question': question, 'ground_truth_sparql': question_data['ground_truth_sparql'], 'method': 'GPT-5 + Prompt Template + GraphRAG', 'model': MODEL, 'temperature': TEMPERATURE, 'reasoning_effort': REASONING_EFFORT, 'max_output_tokens': MAX_OUTPUT_TOKENS, 'status': 'started', 'generated_sparql': '', 'syntax_correct': False, 'execution_success': False, 'semantic_correct': False, 'semantic_compare_mode': None, 'generated_error': None, 'ground_truth_error': None, 'generated_result_count': None, 'ground_truth_result_count': None, 'latency': 0.0, 'tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'retrieved_demo_ids': []}
    demos = retrieve_similar_examples(question=question, demo_pool=demo_pool, hop_level=hop_level, top_k=TOP_K)
    record['retrieved_demo_ids'] = [d['id'] for d in demos]
    model_result = query_gpt5(question, hop_level, demos)
    record['latency'] = model_result['latency']
    record['tokens'] = model_result['tokens']
    record['prompt_tokens'] = model_result['prompt_tokens']
    record['completion_tokens'] = model_result['completion_tokens']
    if not model_result['success']:
        record['status'] = 'api_failure'
        record['generated_error'] = model_result['error']
        return record
    generated_sparql = model_result['generated_sparql']
    record['generated_sparql'] = generated_sparql
    gt_results_raw, gt_error = execute_sparql(question_data['ground_truth_sparql'])
    record['ground_truth_error'] = gt_error
    if gt_error is not None:
        record['status'] = 'ground_truth_failure'
        return record
    gen_results_raw, gen_error = execute_sparql(generated_sparql)
    record['generated_error'] = gen_error
    if gen_error is not None:
        record['status'] = 'syntax_failure'
        return record
    record['syntax_correct'] = True
    record['execution_success'] = True
    gen_norm = normalize_sparql_results(gen_results_raw)
    gt_norm = normalize_sparql_results(gt_results_raw)
    if gen_norm['type'] == 'SELECT':
        record['generated_result_count'] = gen_norm.get('row_count', 0)
    if gt_norm['type'] == 'SELECT':
        record['ground_truth_result_count'] = gt_norm.get('row_count', 0)
    semantic_ok, compare_mode = semantic_results_match(gen_norm, gt_norm)
    record['semantic_correct'] = semantic_ok
    record['semantic_compare_mode'] = compare_mode
    if compare_mode == 'ground_truth_empty_indeterminate':
        record['status'] = 'gt_empty'
    else:
        record['status'] = 'ok'
    return record


def query_claude(question: str, hop_level: int, similar_examples: List[Dict]) -> Dict:
    user_prompt = create_graphrag_prompt(question=question, hop_level=hop_level, similar_examples=similar_examples)
    start = time.perf_counter()
    try:
        response = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, system=SYSTEM_PROMPT, messages=[{'role': 'user', 'content': user_prompt}])
        latency = time.perf_counter() - start
        text_parts = []
        for block in getattr(response, 'content', []) or []:
            if getattr(block, 'type', None) == 'text':
                text_parts.append(getattr(block, 'text', '') or '')
        generated = '\n'.join(text_parts).strip()
        if '```sparql' in generated:
            generated = generated.split('```sparql', 1)[1].split('```', 1)[0].strip()
        elif '```' in generated:
            generated = generated.split('```', 1)[1].split('```', 1)[0].strip()
        usage = getattr(response, 'usage', None)
        input_tokens = int(getattr(usage, 'input_tokens', 0) or 0) if usage else 0
        output_tokens = int(getattr(usage, 'output_tokens', 0) or 0) if usage else 0
        total_tokens = input_tokens + output_tokens
        return {'success': True, 'generated_sparql': generated, 'latency': latency, 'tokens': total_tokens, 'prompt_tokens': input_tokens, 'completion_tokens': output_tokens, 'error': None}
    except Exception as e:
        return {'success': False, 'generated_sparql': '', 'latency': time.perf_counter() - start, 'tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'error': str(e)}


def evaluate_claude_sonnet45(question_data: Dict, demo_pool: List[Dict], pass_idx: int) -> Dict:
    question = question_data['question']
    hop_level = int(question_data['hop_level'])
    record = {'id': question_data['id'], 'pass': pass_idx, 'hop_level': hop_level, 'difficulty': question_data.get('difficulty'), 'question': question, 'ground_truth_sparql': question_data['ground_truth_sparql'], 'method': 'Claude Sonnet 4.5 + Prompt Template + GraphRAG', 'model': MODEL, 'temperature': TEMPERATURE, 'status': 'started', 'generated_sparql': '', 'syntax_correct': False, 'execution_success': False, 'semantic_correct': False, 'semantic_compare_mode': None, 'generated_error': None, 'ground_truth_error': None, 'generated_result_count': None, 'ground_truth_result_count': None, 'latency': 0.0, 'tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'retrieved_demo_ids': []}
    demos = retrieve_similar_examples(question=question, demo_pool=demo_pool, hop_level=hop_level, top_k=TOP_K)
    record['retrieved_demo_ids'] = [d['id'] for d in demos]
    model_result = query_claude(question, hop_level, demos)
    record['latency'] = model_result['latency']
    record['tokens'] = model_result['tokens']
    record['prompt_tokens'] = model_result['prompt_tokens']
    record['completion_tokens'] = model_result['completion_tokens']
    if not model_result['success']:
        record['status'] = 'api_failure'
        record['generated_error'] = model_result['error']
        return record
    generated_sparql = model_result['generated_sparql']
    record['generated_sparql'] = generated_sparql
    gt_results_raw, gt_error = execute_sparql(question_data['ground_truth_sparql'])
    record['ground_truth_error'] = gt_error
    if gt_error is not None:
        record['status'] = 'ground_truth_failure'
        return record
    gen_results_raw, gen_error = execute_sparql(generated_sparql)
    record['generated_error'] = gen_error
    if gen_error is not None:
        record['status'] = 'syntax_failure'
        return record
    record['syntax_correct'] = True
    record['execution_success'] = True
    gen_norm = normalize_sparql_results(gen_results_raw)
    gt_norm = normalize_sparql_results(gt_results_raw)
    if gen_norm['type'] == 'SELECT':
        record['generated_result_count'] = gen_norm.get('row_count', 0)
    if gt_norm['type'] == 'SELECT':
        record['ground_truth_result_count'] = gt_norm.get('row_count', 0)
    semantic_ok, compare_mode = semantic_results_match(gen_norm, gt_norm)
    record['semantic_correct'] = semantic_ok
    record['semantic_compare_mode'] = compare_mode
    if compare_mode == 'ground_truth_empty_indeterminate':
        record['status'] = 'gt_empty'
    else:
        record['status'] = 'ok'
    return record


def gemini_usage(response):
    """Return total/prompt/completion tokens robustly across google-genai versions."""
    usage = getattr(response, 'usage_metadata', None)
    if usage is None:
        return (0, 0, 0)
    prompt = getattr(usage, 'prompt_token_count', None) or getattr(usage, 'input_token_count', None) or 0
    completion = getattr(usage, 'candidates_token_count', None) or getattr(usage, 'output_token_count', None) or 0
    thoughts = getattr(usage, 'thoughts_token_count', None) or 0
    total = getattr(usage, 'total_token_count', None)
    if total is None:
        total = getattr(usage, 'total_tokens', None)
    if total is None:
        total = int(prompt) + int(completion) + int(thoughts)
    return (int(total or 0), int(prompt or 0), int(completion or 0))


def query_gemini(question: str, hop_level: int, similar_examples: List[Dict]) -> Dict:
    user_prompt = create_graphrag_prompt(question=question, hop_level=hop_level, similar_examples=similar_examples)
    start = time.perf_counter()
    try:
        response = client.models.generate_content(model=MODEL, contents=user_prompt, config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=TEMPERATURE, max_output_tokens=MAX_OUTPUT_TOKENS))
        latency = time.perf_counter() - start
        text_out = (response.text or '').strip()
        if '```sparql' in text_out:
            text_out = text_out.split('```sparql', 1)[1].split('```', 1)[0].strip()
        elif '```' in text_out:
            text_out = text_out.split('```', 1)[1].split('```', 1)[0].strip()
        total_tokens, prompt_tokens, completion_tokens = gemini_usage(response)
        return {'success': True, 'generated_sparql': text_out, 'latency': latency, 'tokens': total_tokens, 'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens, 'error': None}
    except Exception as e:
        return {'success': False, 'generated_sparql': '', 'latency': time.perf_counter() - start, 'tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'error': str(e)}


def evaluate_gemini37_flash(question_data: Dict, demo_pool: List[Dict], pass_idx: int) -> Dict:
    question = question_data['question']
    hop_level = int(question_data['hop_level'])
    record = {'id': question_data['id'], 'pass': pass_idx, 'hop_level': hop_level, 'difficulty': question_data.get('difficulty'), 'question': question, 'ground_truth_sparql': question_data['ground_truth_sparql'], 'method': 'Gemini 3.7 Flash + Prompt Template + GraphRAG', 'model': MODEL, 'temperature': TEMPERATURE, 'status': 'started', 'generated_sparql': '', 'syntax_correct': False, 'execution_success': False, 'semantic_correct': False, 'semantic_compare_mode': None, 'generated_error': None, 'ground_truth_error': None, 'generated_result_count': None, 'ground_truth_result_count': None, 'latency': 0.0, 'tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'retrieved_demo_ids': []}
    demos = retrieve_similar_examples(question=question, demo_pool=demo_pool, hop_level=hop_level, top_k=TOP_K)
    record['retrieved_demo_ids'] = [d['id'] for d in demos]
    model_result = query_gemini(question, hop_level, demos)
    record['latency'] = model_result['latency']
    record['tokens'] = model_result['tokens']
    record['prompt_tokens'] = model_result['prompt_tokens']
    record['completion_tokens'] = model_result['completion_tokens']
    if not model_result['success']:
        record['status'] = 'api_failure'
        record['generated_error'] = model_result['error']
        return record
    generated_sparql = model_result['generated_sparql']
    record['generated_sparql'] = generated_sparql
    gt_results_raw, gt_error = execute_sparql(question_data['ground_truth_sparql'])
    record['ground_truth_error'] = gt_error
    if gt_error is not None:
        record['status'] = 'ground_truth_failure'
        return record
    gen_results_raw, gen_error = execute_sparql(generated_sparql)
    record['generated_error'] = gen_error
    if gen_error is not None:
        record['status'] = 'syntax_failure'
        return record
    record['syntax_correct'] = True
    record['execution_success'] = True
    gen_norm = normalize_sparql_results(gen_results_raw)
    gt_norm = normalize_sparql_results(gt_results_raw)
    if gen_norm['type'] == 'SELECT':
        record['generated_result_count'] = gen_norm.get('row_count', 0)
    if gt_norm['type'] == 'SELECT':
        record['ground_truth_result_count'] = gt_norm.get('row_count', 0)
    semantic_ok, compare_mode = semantic_results_match(gen_norm, gt_norm)
    record['semantic_correct'] = semantic_ok
    record['semantic_compare_mode'] = compare_mode
    if compare_mode == 'ground_truth_empty_indeterminate':
        record['status'] = 'gt_empty'
    else:
        record['status'] = 'ok'
    return record


def load_llama_model():
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f'Local Llama model path does not exist: {MODEL_PATH}\nSet the LLAMA_MODEL_PATH environment variable to the local HF snapshot/model directory.')
    print('Loading local Llama 3.1 70B in 4-bit NF4...')
    
    quant_config = BitsAndBytesConfig(load_in_4bit=LOAD_IN_4BIT, bnb_4bit_quant_type=QUANTIZATION, bnb_4bit_compute_dtype=getattr(torch, COMPUTE_DTYPE), bnb_4bit_use_double_quant=DOUBLE_QUANT)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, quantization_config=quant_config, device_map='auto', max_memory={0: '44GiB', 1: '44GiB', 'cpu': '100GiB'}, torch_dtype=getattr(torch, COMPUTE_DTYPE), low_cpu_mem_usage=True, local_files_only=True)
    model.eval()
    print('Llama model loaded.')
    return (tokenizer, model)


def _llama_input_device():
    """
    Resolve the correct input device for a model sharded by Accelerate/device_map='auto'.
    Avoid relying on LLAMA_MODEL.device, which can be unreliable for multi-GPU sharded models.
    """
    global LLAMA_MODEL
    try:
        dev = LLAMA_MODEL.get_input_embeddings().weight.device
        if str(dev) != 'meta':
            return dev
    except Exception:
        pass
    for p in LLAMA_MODEL.parameters():
        if str(p.device) != 'meta':
            return p.device
    raise RuntimeError('Could not determine a valid Llama input device.')


def prepare_chat_inputs(messages):
    """
    Robustly prepare chat-template inputs across Transformers versions.

    Some Transformers versions return a plain Tensor from apply_chat_template,
    while others return a BatchEncoding-like object. This helper supports both.
    """
    global TOKENIZER, LLAMA_MODEL
    encoded = TOKENIZER.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt')
    input_device = _llama_input_device()
    if hasattr(encoded, 'keys') and 'input_ids' in encoded:
        input_ids = encoded['input_ids'].to(input_device)
        if 'attention_mask' in encoded:
            attention_mask = encoded['attention_mask'].to(input_device)
        else:
            attention_mask = torch.ones_like(input_ids)
    else:
        input_ids = encoded.to(input_device)
        attention_mask = torch.ones_like(input_ids)
    return (input_ids, attention_mask)


def query_llama(question: str, hop_level: int, similar_examples: List[Dict]) -> Dict:
    global TOKENIZER, LLAMA_MODEL
    user_prompt = create_graphrag_prompt(question=question, hop_level=hop_level, similar_examples=similar_examples)
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': user_prompt}]
    start = time.perf_counter()
    try:
        input_ids, attention_mask = prepare_chat_inputs(messages)
        prompt_tokens = int(input_ids.shape[-1])
        generation_kwargs = {'max_new_tokens': MAX_NEW_TOKENS, 'do_sample': DO_SAMPLE, 'pad_token_id': TOKENIZER.pad_token_id, 'eos_token_id': TOKENIZER.eos_token_id, 'use_cache': True}
        with torch.inference_mode():
            output_ids = LLAMA_MODEL.generate(input_ids=input_ids, attention_mask=attention_mask, **generation_kwargs)
        latency = time.perf_counter() - start
        generated_ids = output_ids[0, prompt_tokens:]
        completion_tokens = int(generated_ids.shape[-1])
        total_tokens = prompt_tokens + completion_tokens
        generated = TOKENIZER.decode(generated_ids, skip_special_tokens=True).strip()
        if '```sparql' in generated:
            generated = generated.split('```sparql', 1)[1].split('```', 1)[0].strip()
        elif '```' in generated:
            generated = generated.split('```', 1)[1].split('```', 1)[0].strip()
        return {'success': True, 'generated_sparql': generated, 'latency': latency, 'tokens': total_tokens, 'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens, 'error': None, 'traceback': None}
    except Exception as e:
        return {'success': False, 'generated_sparql': '', 'latency': time.perf_counter() - start, 'tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'error': str(e), 'traceback': traceback.format_exc()}


def evaluate_llama31_70b(question_data: Dict, demo_pool: List[Dict], pass_idx: int) -> Dict:
    question = question_data['question']
    hop_level = int(question_data['hop_level'])
    record = {'id': question_data['id'], 'pass': pass_idx, 'hop_level': hop_level, 'difficulty': question_data.get('difficulty'), 'question': question, 'ground_truth_sparql': question_data['ground_truth_sparql'], 'method': 'Llama 3.1 70B + Prompt Template + GraphRAG', 'model': MODEL, 'temperature': TEMPERATURE, 'status': 'started', 'generated_sparql': '', 'syntax_correct': False, 'execution_success': False, 'semantic_correct': False, 'semantic_compare_mode': None, 'generated_error': None, 'generated_traceback': None, 'ground_truth_error': None, 'generated_result_count': None, 'ground_truth_result_count': None, 'latency': 0.0, 'tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'retrieved_demo_ids': []}
    demos = retrieve_similar_examples(question=question, demo_pool=demo_pool, hop_level=hop_level, top_k=TOP_K)
    record['retrieved_demo_ids'] = [d['id'] for d in demos]
    model_result = query_llama(question, hop_level, demos)
    record['latency'] = model_result['latency']
    record['tokens'] = model_result['tokens']
    record['prompt_tokens'] = model_result['prompt_tokens']
    record['completion_tokens'] = model_result['completion_tokens']
    if not model_result['success']:
        record['status'] = 'inference_failure'
        record['generated_error'] = model_result['error']
        record['generated_traceback'] = model_result.get('traceback')
        return record
    generated_sparql = model_result['generated_sparql']
    record['generated_sparql'] = generated_sparql
    gt_results_raw, gt_error = execute_sparql(question_data['ground_truth_sparql'])
    record['ground_truth_error'] = gt_error
    if gt_error is not None:
        record['status'] = 'ground_truth_failure'
        return record
    gen_results_raw, gen_error = execute_sparql(generated_sparql)
    record['generated_error'] = gen_error
    if gen_error is not None:
        record['status'] = 'syntax_failure'
        return record
    record['syntax_correct'] = True
    record['execution_success'] = True
    gen_norm = normalize_sparql_results(gen_results_raw)
    gt_norm = normalize_sparql_results(gt_results_raw)
    if gen_norm['type'] == 'SELECT':
        record['generated_result_count'] = gen_norm.get('row_count', 0)
    if gt_norm['type'] == 'SELECT':
        record['ground_truth_result_count'] = gt_norm.get('row_count', 0)
    semantic_ok, compare_mode = semantic_results_match(gen_norm, gt_norm)
    record['semantic_correct'] = semantic_ok
    record['semantic_compare_mode'] = compare_mode
    if compare_mode == 'ground_truth_empty_indeterminate':
        record['status'] = 'gt_empty'
    else:
        record['status'] = 'ok'
    return record


EVALUATORS = {k: globals()["evaluate_" + k] for k in CONFIG}


def validate(hop):
    rows = json.loads((ROOT / "benchmarks/multihop/multihop.json").read_bytes())
    for items, count in ((rows, 150), (DEMOS, 36)):
        if len(items) != count or len({q["id"] for q in items}) != count:
            raise ValueError("Invalid IDs or item count")
        for q in items:
            if not q["question"].strip() or not q["ground_truth_sparql"].strip():
                raise ValueError(q["id"])
    for level in (1, 2, 3):
        if sum(q["hop_level"] == level for q in rows) != 50:
            raise ValueError("Invalid hop distribution")
    if not SYSTEM_PROMPT.strip():
        raise ValueError("Missing system prompt")
    selected = [q for q in rows if hop in ("all", str(q["hop_level"]))]
    for q in selected:
        examples = retrieve_similar_examples(q["question"], DEMOS, q["hop_level"], TOP_K)
        create_graphrag_prompt(q["question"], q["hop_level"], examples)
    return selected


def report(rows, questions):
    expected = {q["id"]: q for q in questions}
    seen = set()
    for row in rows:
        q = expected[row["id"]]
        for field in ("question", "hop_level", "ground_truth_sparql"):
            if row[field] != q[field]:
                raise ValueError("Benchmark mismatch")
        if row["model"] != MODEL or any(type(row[k]) is not bool for k in
                ("syntax_correct", "execution_success", "semantic_correct")):
            raise ValueError("Invalid model or flags")
        if row["execution_success"] != row["syntax_correct"] or (
                row["semantic_correct"] and not row["syntax_correct"]):
            raise ValueError("Inconsistent scores")
        pair = (row["pass"], row["id"])
        if pair in seen:
            raise ValueError("Duplicate response")
        seen.add(pair)
    if seen != {(i, q) for i in range(1, NUM_PASSES + 1) for q in expected}:
        raise ValueError("Missing or unexpected responses")
    passes = [summarize_pass([r for r in rows if r["pass"] == i], i)
              for i in range(1, NUM_PASSES + 1)]
    result = {}
    for hop in ["all"] + sorted({str(q["hop_level"]) for q in questions}):
        group = passes if hop == "all" else [x["by_hop"][hop] for x in passes]
        result[hop] = {"total": sum(x["total"] for x in group)}
        for metric in ("syntax", "semantic"):
            values = [100 * x[metric + "_accuracy"] for x in group]
            result[hop][metric] = dict(correct=sum(x[metric + "_correct"] for x in group),
                                      mean_pct=mean(values), sample_sd_pp=stdev(values),
                                      population_sd_pp=pstdev(values))
    return result


def main():
    parser = argparse.ArgumentParser(description="CAM multi-hop SPARQL evaluation")
    parser.add_argument("--model", choices=CONFIG, required=True)
    parser.add_argument("--hop", choices=("1", "2", "3", "all"), default="all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", type=Path)
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.run != bool(args.output) or (args.output and args.output.exists()):
        parser.error("Use --run with --output and a new file")
    settings = CONFIG[args.model]
    for name in ("MODEL", "TEMPERATURE", "REASONING_EFFORT", "NUM_PASSES", "TOP_K",
                 "MAX_TOKENS", "MAX_OUTPUT_TOKENS", "MAX_NEW_TOKENS", "DO_SAMPLE",
                 "QUANTIZATION", "DOUBLE_QUANT", "COMPUTE_DTYPE", "LOAD_IN_4BIT"):
        if name in settings:
            globals()[name] = settings[name]
    questions = validate(args.hop)
    if args.offline:
        data = args.offline.read_text(encoding="utf-8-sig")
        rows = json.loads(data) if data.lstrip().startswith("[") else [
            json.loads(line) for line in data.splitlines() if line.strip()]
        rows = [r for r in rows if args.hop in ("all", str(r["hop_level"]))]
    elif args.run:
        connect(args.model)
        validate_ground_truth_questions(questions)
        rows = []
        with args.output.open("x", encoding="utf8") as stream:
            for i in range(1, NUM_PASSES + 1):
                for q in questions:
                    row = EVALUATORS[args.model](q, DEMOS, i)
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    rows.append(row)
    else:
        print(f"Local validation passed for {MODEL}, {len(questions)} questions")
        return
    print(json.dumps(report(rows, questions), indent=2))


if __name__ == "__main__":
    main()
