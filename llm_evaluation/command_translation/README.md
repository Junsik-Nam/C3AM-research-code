# C³AM | CAM Command Translation

## Experimental Results

Section 4.4 evaluates how five language models translate 200 natural-language requests into PowerMill-style command text under four prompting strategies. Each model and strategy uses five passes over the same requests, yielding 1,000 responses per condition.

## Figure 8 and Table 5 — CAM Command Translation Accuracy (%)

| Model | Zero-shot | ICL | CoT | CoT+ICL |
|---|---:|---:|---:|---:|
| GPT-4o | 13.70 ± 0.27 | 89.20 ± 0.27 | 9.60 ± 0.82 | **89.70 ± 0.27** |
| GPT-5 | 3.70 ± 0.27 | 95.10 ± 0.42 | 3.70 ± 0.84 | **95.40 ± 0.22** |
| Claude Sonnet 4.5 | 13.50 ± 0.35 | 93.00 ± 0.00 | 14.00 ± 0.35 | **95.00 ± 0.00** |
| Gemini 3.7 Flash | 27.90 ± 0.42 | 92.30 ± 0.27 | 27.20 ± 1.15 | **92.80 ± 0.57** |
| Llama 3.1 70B | 1.00 ± 0.00 | 94.50 ± 0.00 | 0.00 ± 0.00 | **96.50 ± 0.00** |

Values are mean accuracy ± sample standard deviation across five passes. Bold marks the highest observed mean for each model. Accuracy ranged from 1.00% to 27.90% for zero-shot, 89.20% to 95.10% for ICL, 0.00% to 27.20% for CoT and 89.70% to 96.50% for CoT+ICL. Llama 3.1 70B with CoT+ICL recorded the highest observed mean (96.50%). These comparisons are descriptive.

## Data and prompts

The paper discusses material, tools, coordinate systems, tool-paths and simulation-related operations. The benchmark preserves nine source labels without imposing a mapping to these five areas. Each JSON record has test_id, category, difficulty, user_request and one expected_command. Keep the original text, punctuation and order.

Zero-shot asks for a command directly. CoT requests internal reasoning and only the final command. ICL and CoT+ICL both use the same 69 ordered demonstrations in icl.json. The Llama system instruction is stored separately from each user template.

## Scoring

Strip surrounding Markdown fences, split after the first applicable command or answer marker in the parser's priority list, join nonempty lines with spaces and remove matching outer quotes. Apply the same parser to all strategies. Compare the whole extracted command with the reference after uppercasing, collapsing whitespace, removing spaces around semicolons and stripping trailing semicolons. Order and numeric spelling matter. Each match earns one point. Similarity and parameter diagnostics do not affect accuracy.

Empty, ERROR and UNKNOWN predictions are marked failed and retained. Generation exceptions count as ERROR. Divide correct responses by 200 per pass. The script reports the mean, sample SD and population SD in percentage points. This is text evaluation only. Commands are never sent to CAM software or executed. A match does not establish operational validity.

## Local checks and replay

Run from this directory with Python 3.10+ and the standard library. Keep the three directory trees together. The default checks inputs locally.

```sh
python evaluate.py --model gpt4o
python evaluate.py --model gpt4o --strategy icl
python evaluate.py --model gpt4o --offline predictions.jsonl
```

Choose zero_shot, icl, cot, cot_icl or all (default). Offline mode accepts JSONL, JSON arrays and CSV with model identifier, strategy, pass (1–5), test_id and raw_response. Preserve api_error or inference_error on failures. The original few_shot and cot_few_shot labels are accepted. Provide one complete set per selected strategy. The evaluator recomputes scores from text and checks IDs.

## Optional generation

Only --run enables inference. Use a new output path. Calls may incur charges. Keep credentials in the environment and output files private.

```sh
python evaluate.py --model gpt4o --strategy all --run --output predictions.jsonl
```

| Model key | Packages | Environment |
|---|---|---|
| gpt4o | langchain-openai | OPENAI_API_KEY |
| gpt5 | openai | OPENAI_API_KEY |
| claude_sonnet45 | anthropic | ANTHROPIC_API_KEY |
| gemini37_flash | google-genai | GOOGLE_API_KEY |
| llama31_70b | torch, transformers, accelerate, bitsandbytes | LLAMA_MODEL_PATH |

See model_config.json for identifiers and generation settings. GPT-5 and Gemini use reconstructed provider adapters and the shared prompt templates. Their historical call implementations and exact prompt text are unconfirmed. GPT-4o uses a related single-pass implementation configured for five passes. Unspecified generation options use provider defaults. Llama requires a local snapshot and compatible NF4 and bfloat16 hardware. The original memory map budgets 44 GiB per GPU on two GPUs and 100 GiB of CPU memory. Provider and library versions can change results.
