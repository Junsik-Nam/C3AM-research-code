# C³AM Section 4.1 — Intent classification

Use one evaluator for five models. Each model uses four prompts and the run count recorded in `model_config.json`. The default command checks local files without loading a model or contacting a service.

## Local check

Use Python 3.10 or newer. From the repository root, run the following commands. No third-party packages or credentials are required for these checks.

~~~sh
cd llm_evaluation/intent_classification
python evaluate.py --help
python evaluate.py --model gpt4o
python evaluate.py --model gpt5
python evaluate.py --model claude_sonnet45
python evaluate.py --model gemini37_flash
python evaluate.py --model llama31_70b
~~~

The evaluator resolves data paths relative to its own location. It verifies 200 distinct IDs, 100 original and paraphrase pairs with matching ground truth, and four model-specific templates.

## Model selection

| --model | Dependency for inference | Environment variable |
|---|---|---|
| gpt4o | langchain-openai | OPENAI_API_KEY |
| gpt5 | langchain-openai | OPENAI_API_KEY |
| claude_sonnet45 | langchain-anthropic | ANTHROPIC_API_KEY |
| gemini37_flash | langchain-google-genai | GOOGLE_API_KEY |
| llama31_70b | torch, transformers, accelerate, bitsandbytes | LLAMA_MODEL_PATH (optional local snapshot) |

Keep credentials in the environment. Configuration entries contain the model identifier, explicit generation settings, repeat count and delay. Unspecified generation options follow the client or model defaults. Check provider availability before live use. Llama loads local files only, using the configured cached revision or the supplied snapshot. Check GPU memory limits before running.

## Optional inference

The following command enables inference and may incur charges. With the supplied configuration it makes 4,000 prediction attempts for one model (200 requests × 4 strategies × 5 runs).

~~~sh
python evaluate.py --model gpt4o --run --output gpt4o_predictions.jsonl
~~~

Choose a new output filename in an existing directory. Existing files are never overwritten. Each JSONL record contains the model, prompt, run, question ID, pair ID, prediction, correctness and exception type. Keep generated predictions outside version control.

## Prompts and scoring

The benchmark in `benchmarks/intent_classification` links original requests (C) and paraphrases (V) using pair IDs (P). The three labels are Feature Recognition, Toolpath Generation and PowerMILL Command.

The prompt files in `prompts/intent_classification` retain the zero-shot, ICL, CoT and CoT+ICL user messages. ICL uses eight examples and CoT+ICL uses six. No separate system message is supplied. Claude uses its own FINAL response format and multiline parser. Other models use category-name matching with keyword fallbacks. A prediction counts as correct only when the parsed category equals the ground truth exactly. Unrecognized responses and failed calls count as UNKNOWN and are scored as incorrect.
