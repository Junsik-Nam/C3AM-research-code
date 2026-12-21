# C³AM | Multi-hop reasoning

Mean accuracy (%) by hop level, Section 4.3, Figure 7(c–d). Each cell summarizes five passes of 50 requests. Both metrics use the same responses.

| Model | Syntax 1 | Syntax 2 | Syntax 3 | Semantic 1 | Semantic 2 | Semantic 3 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-4o | 100.0 | 96.0 | 69.2 | 84.4 | 65.6 | 38.0 |
| GPT-5 | 100.0 | 100.0 | 98.4 | 93.2 | 77.6 | 82.0 |
| Claude Sonnet 4.5 | 100.0 | 100.0 | 99.6 | 92.0 | 68.0 | 68.4 |
| Gemini 3.7 Flash | 100.0 | 88.0 | 78.0 | 97.6 | 72.4 | 67.6 |
| Llama 3.1 70B | 100.0 | 84.0 | 58.0 | 86.0 | 64.0 | 36.0 |

## Benchmark and prompts

The benchmark is a JSON array of 150 records. Each contains id, hop_level, difficulty, question, ground_truth_sparql and expected_answer. The last field specifies execution_result. Reference answers are computed on the graph. Two pairs of 2-hop IDs share identical text and queries. Preserve every ID and its weight.

The shared system message in prompts.json defines CAM types, properties, prefixes and query constraints. From 36 separate examples, retrieve three from the target hop by descending Jaccard similarity of lowercase token sets. Pool order resolves ties. The user template inserts the hop, examples and request. Each provider returns one query. The evaluator extracts the first SPARQL code block, falls back to a generic fenced block, or uses the stripped response.

## Local use

Use Python 3.10+ in this directory. Keep benchmarks, prompts and llm_evaluation under one root. Input checks and offline scoring use the standard library.

```sh
python evaluate.py --model gpt4o
python evaluate.py --model gpt5 --hop 3
python evaluate.py --model gpt4o --hop all --offline predictions.jsonl
```

Choose 1, 2, 3 or all (default). Offline mode reads one model's JSON array or JSONL output. Supply all five passes for the selected IDs with the original record fields, including model, pass, id, question, hop_level, ground_truth_sparql, status, latency, tokens, execution_success, syntax_correct and semantic_correct. It aggregates saved flags and checks coverage. Recomputing query equivalence requires execution results. Both sample and population SD are reported in percentage points.

## Live evaluation

Only --run enables graph access and inference. Calls may incur charges. Install SPARQLWrapper plus the selected provider packages and set the corresponding environment variables. See model_config.json for identifiers, generation limits and decoding.

| Model key | Packages | Environment variable |
|---|---|---|
| gpt4o, gpt5 | openai | OPENAI_API_KEY |
| claude_sonnet45 | anthropic | ANTHROPIC_API_KEY |
| gemini37_flash | google-genai | GOOGLE_API_KEY |
| llama31_70b | torch, transformers, accelerate, bitsandbytes | LLAMA_MODEL_PATH |

Llama uses a local snapshot, 4-bit NF4 with double quantization and bfloat16. The memory map assumes two GPUs with 44 GiB each and a 100 GiB CPU budget. Provider versions and decoding defaults can affect results.

Set GRAPHDB_ENDPOINT to the full repository query URL. Set GRAPHDB_USERNAME and GRAPHDB_PASSWORD together if required. Use an isolated read-only repository, disable external federation and updates on the server, and impose resource limits. Model-generated queries are executed directly. Keep output and errors private.

Full reproduction requires the original CAM graph snapshot, namespace http://example.org/cam#, feature types, operation links, tools, conditions, labels, units and matching inference settings. The repository example graph lacks the required feature types and cannot support the full benchmark. The full graph is outside this package. The runner validates reference queries before scoring. Use a new output path.

```sh
python evaluate.py --model gpt4o --hop all --run --output predictions.jsonl
```

## Scoring

Syntax credit requires successful GraphDB execution of the generated query. Empty SELECT bindings still pass syntax. Query errors, including endpoint timeouts, fail. There is no separate parser, query repair or application-level retry.

Semantic credit requires execution success and matching results. ASK compares booleans. SELECT compares sorted rows of sorted, type-tagged values, preserving duplicates and ignoring variable names, column order and row order. Numeric strings are converted to floats and rounded to eight decimal places. Other values retain their exact text, including URI strings. RDF datatype and language metadata are ignored. A reference SELECT with no rows fails preflight and cannot earn semantic credit. Incorrect answers score zero even when executable. No partial credit is used.

Each metric divides correct responses by all requests in a pass, including generation failures and execution errors. Average the five pass percentages with equal weights. A failed reference preflight stops the run.
