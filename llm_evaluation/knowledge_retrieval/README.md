# C³AM | CAM knowledge retrieval

This release covers Section 4.3, Figure 7(a–b) and Table S7. It combines the experiment notebooks into one evaluator. Multi-hop tasks and historical predictions are outside this release.

## Experimental results

Section 4.3 evaluates five language models on [200 CAM requests](../../benchmarks/knowledge_retrieval/knowledge_retrieval.json) covering 32 machining features. With LLM + Template + GraphRAG, the five models achieved mean scores of **93.24–95.74%** for parameter retrieval and **99.98–100.00%** for operation retrieval.

The tables show the values reported in Supplementary Table S7 as **mean ± sample standard deviation** across five runs. Scores include partial credit. Each run contributes equally to the mean.

### Figure 7(a) — CAM parameter retrieval (%)

| Model | LLM Only | LLM + GraphRAG | LLM + Template + GraphRAG |
|---|---:|---:|---:|
| GPT-4o | 34.16 ± 0.31 | 62.67 ± 0.25 | 95.72 ± 0.00 |
| GPT-5 | 28.23 ± 0.34 | 50.52 ± 0.66 | 95.14 ± 0.19 |
| Claude Sonnet 4.5 | 22.93 ± 0.20 | 53.74 ± 0.23 | 93.24 ± 0.08 |
| Gemini 3.7 Flash | 40.26 ± 0.54 | 64.64 ± 0.63 | 95.74 ± 0.02 |
| Llama 3.1 70B | 41.57 ± 0.00 | 65.83 ± 0.00 | 94.79 ± 0.00 |

### Figure 7(b) — CAM operation retrieval (%)

| Model | LLM Only | LLM + GraphRAG | LLM + Template + GraphRAG |
|---|---:|---:|---:|
| GPT-4o | 88.78 ± 0.08 | 96.12 ± 0.15 | 100.00 ± 0.00 |
| GPT-5 | 87.28 ± 0.24 | 94.15 ± 0.49 | 100.00 ± 0.00 |
| Claude Sonnet 4.5 | 92.78 ± 0.19 | 98.12 ± 0.15 | 99.98 ± 0.04 |
| Gemini 3.7 Flash | 85.83 ± 0.29 | 99.28 ± 0.01 | 100.00 ± 0.00 |
| Llama 3.1 70B | 85.12 ± 0.00 | 99.30 ± 0.00 | 100.00 ± 0.00 |

Each model and configuration had 1,000 scheduled responses (200 requests × 5 runs). For Gemini 3.7 Flash with LLM + GraphRAG, 22 responses were excluded after JSON parsing failed during SPARQL generation. The evaluation included 978 responses for that condition and 1,000 for each of the other 14 conditions, for a total of **14,978 evaluated responses**.

## Start locally

From this directory, use Python 3.10+ with the standard library. Keep the three directory trees together.

```sh
python evaluate.py --model gpt4o
python evaluate.py --model gpt4o --configuration llm_only --offline archive.jsonl
```

The first command checks inputs locally. The second rescales scores from your own saved predictions by recomputing partial credit. Supply a JSON array or JSONL records with pass (1–5), id or query_id, and prediction (parsed operation list) or gpt_answer (raw text). Keep failure records and success flags. Use a single configuration for untagged archives. For all configurations, tag each record with configuration. Check completeness before comparing runs.

Only --run enables inference and may incur charges. Use a fresh output file and keep results private.

```sh
python evaluate.py --model gpt4o --configuration llm_only --run --output predictions.jsonl
```

## Data and prompts

The benchmark preserves 200 requests for 32 features. Each record contains id, query, base_id, variant, difficulty, feature_name, feature_type, expected dimensions and ground_truth keyed by configuration. Each reference list contains one or two ordered operations. Dimensions and tool diameters use mm, feed uses mm/min and spindle speed uses rpm. No unit conversion is applied. Preserve original step values and blank operation labels. The template query can recover labels from URIs and retrieve step fields that the other reference queries leave at zero.

Each prompt JSON links models to shared templates. Keep escaped braces, examples and provider-specific instructions intact. Dynamic context comes from the query results. Choose --configuration (default all).

- llm_only requests operations directly. Without GRAPHDB_ENDPOINT the unified runner uses archived references for scoring. The original notebooks queried the graph for references.
- llm_graph generates SPARQL from the schema and request, then uses up to five result rows or fallback context for the answer.
- llm_template_graph extracts structured feature JSON, applies a fixed dimensional query with a 30% window and normalized distance ranking, then formats the retrieved context for generation.

## Live dependencies

Install only the packages needed for the selected provider. See model_config.json for identifiers, generation budgets and local revision. Set secrets outside the repository.

| --model | Package | Environment |
|---|---|---|
| gpt4o, gpt5 | openai | OPENAI_API_KEY |
| claude_sonnet45 | anthropic | ANTHROPIC_API_KEY |
| gemini37_flash | google-genai | GOOGLE_API_KEY |
| llama31_70b | torch, transformers, accelerate, bitsandbytes | LLAMA_MODEL_PATH for local weights or the configured cached snapshot |

Llama requires compatible hardware for 4-bit NF4 and bfloat16. Historical model aliases, SDK defaults, package versions and hardware availability can affect reproduction.

For graph access install SPARQLWrapper and rdflib. Import the original full CAM snapshot into an isolated GraphDB repository with matching inference settings. Verify the http://example.org/cam# namespace, exact feature identifiers, type and dimension triples, operation links, tools and conditions. Set GRAPHDB_ENDPOINT to the complete repository query URL. For authentication set GRAPHDB_USER and GRAPHDB_PASSWORD together. Use a read-only account with restricted network access and query limits. The runner restricts queries to local SELECT operations and rejects SERVICE and FROM clauses. This safeguard can reject queries accepted by earlier notebooks.

The repository example graph covers none of the 32 exact benchmark identifiers. The ontology and example alone cannot reproduce full retrieval. The full snapshot is unavailable here. Archived scoring requires no server.

## Table S7 scoring

Parameter credit for llm_only and llm_template_graph is 0.2 times the smaller/larger operation count ratio plus 0.4 tool diameter, 0.2 feed and 0.2 rpm mean credits. Pair operations in list order through the shorter list. For absolute relative error e use max(0, 1 − k × max(0, e − t)). Use (t, k) = (0.1, 5) for diameter and (0.2, 2) for feed and rpm. Skip nonpositive feed and rpm references. Template scoring also skips nonpositive reference diameters.

For llm_graph score each predicted field against the closest positive reference for that field across operations. References can be reused. Weight fractions within 20% by 0.4, 0.2 and 0.2 respectively. There is no count term or rescaling. The maximum is 0.8. Step fields receive no credit in any mode.

Operation credit sums three terms. Use 40% keyword recall for center, drill, rough and finish substrings (0.5 recall for an empty reference set), 30% fraction of tools at most 1.1 times the reference dimension (diameter, then sizeX, then 100), and 30% fraction of feed and rpm checks in [10, 10000] and [100, 30000] respectively. Exact operation strings are unnecessary.

Run five passes over 200 requests. Failed llm_graph attempts flagged success=false are excluded from that pass. Empty predictions in the other modes score zero. Preserve errors when replaying. Average valid scores within each pass, then give the five pass means equal weight and multiply by 100. Report sample standard deviation across pass percentages. Count full credit separately using score == 1. The Llama direct notebook currently specifies one pass, while its saved output and archive show five. This release follows the archive. Offline replay validates scoring only. Live behavior and graph equivalence remain unverified.
