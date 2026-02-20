# Coding Agent Student Tasks — Hugging Face Transformers

> **Repo:** `huggingface/transformers`
> **Language:** Python
> **Scope:** Core library (`src/transformers/`), tests (`tests/`), docs (`docs/`)

---

## Category Reference

| Category                        | Label            | %   |
| ------------------------------- | ---------------- | --- |
| Fix – Small / Local             | `FIX_LOCAL`      | 20% |
| Fix – Deep / Multi-file         | `FIX_MULTI`      | 20% |
| Additive – Independent          | `ADD_INDEP`      | 15% |
| Additive – Dependent            | `ADD_DEP`        | 15% |
| Refactor – Local                | `REFACTOR_LOCAL` | 10% |
| Refactor – API / Multi-file     | `REFACTOR_API`   | 10% |
| Hardening / Edge cases          | `HARDEN`         | 5%  |
| Docs / Tests Sync               | `DOCS_TESTS`     | 5%  |

---

## Part 1 — Mixed Category Tasks (10 tasks)

---

### Task 1: `fix_strtobool_none_crash`

**Category:** `FIX_LOCAL`

**Prompt:**
> The utility function `strtobool` in `src/transformers/utils/generic.py` crashes with an `AttributeError` when called with `None` instead of a string (this can happen when `os.getenv()` returns `None`). Fix the function to raise a clear `ValueError` for non-string inputs rather than crashing on `.lower()`. Add a regression test in `tests/utils/test_generic.py` that verifies both `None` and non-string types produce a `ValueError`.

```json
{
  "id": 1,
  "name": "fix_strtobool_none_crash",
  "category": "FIX_LOCAL",
  "language": "python",
  "files_expected": "1-2",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": false
}
```

---

### Task 2: `fix_aggregation_offset_mismatch`

**Category:** `FIX_MULTI`

**Prompt:**
> In the `TokenClassificationPipeline` (`src/transformers/pipelines/token_classification.py`), when `aggregation_strategy` is set to `AggregationStrategy.AVERAGE` and the tokenizer produces sub-word tokens with discontinuous `offset_mapping` (e.g. tokens with gaps between them), the `aggregate` method can silently produce entity spans that don't match the original text. Identify the root cause in the `aggregate` and `group_sub_entities` methods, fix the span merging logic, and update the corresponding pipeline tests in `tests/pipelines/test_pipelines_token_classification.py` to cover discontinuous offset inputs. Ensure the `group_entities` output `start`/`end` values always align with the actual character positions.

```json
{
  "id": 2,
  "name": "fix_aggregation_offset_mismatch",
  "category": "FIX_MULTI",
  "language": "python",
  "files_expected": ">1",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": false
}
```

---

### Task 3: `add_config_diff_utility`

**Category:** `ADD_INDEP`

**Prompt:**
> Add a standalone utility function `diff_configs(config_a: PreTrainedConfig, config_b: PreTrainedConfig) -> dict` in a new file `src/transformers/utils/config_diff.py`. The function should compare two configuration objects and return a dictionary with keys `"added"`, `"removed"`, and `"changed"` (where `"changed"` maps attribute names to `{"old": ..., "new": ...}` tuples). Ignore private attributes (starting with `_`). No existing code should be modified. Add tests in `tests/utils/test_config_diff.py` that use `BertConfig` with different parameter values.

```json
{
  "id": 3,
  "name": "add_config_diff_utility",
  "category": "ADD_INDEP",
  "language": "python",
  "files_expected": "2",
  "dependency": "independent",
  "requires_tests": true,
  "behavior_preserving": true
}
```

---

### Task 4: `add_pipeline_confidence_threshold`

**Category:** `ADD_DEP`

**Prompt:**
> Add a `confidence_threshold` parameter to `TextClassificationPipeline` in `src/transformers/pipelines/text_classification.py`. When set (a float between 0 and 1), the `postprocess` method should filter out predictions whose `score` falls below the threshold. Follow the existing pattern used by `top_k` for parameter handling (accepted via `__call__`, passed through `_sanitize_parameters`, forwarded to `postprocess`). If all predictions are filtered, return an empty list. Update the pipeline docstring and add tests to `tests/pipelines/test_pipelines_text_classification.py`.

```json
{
  "id": 4,
  "name": "add_pipeline_confidence_threshold",
  "category": "ADD_DEP",
  "language": "python",
  "files_expected": ">1",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": false
}
```

---

### Task 5: `add_config_validate_helper`

**Category:** `ADD_DEP`

**Prompt:**
> Add a `validate()` method to `PreTrainedConfig` in `src/transformers/configuration_utils.py` that checks for common misconfiguration patterns: (1) `num_attention_heads` not dividing `hidden_size` evenly, (2) `vocab_size <= 0`, (3) `max_position_embeddings <= 0`. The method should return a list of warning strings (empty if valid). Reuse the existing `attribute_map` to resolve aliased attribute names. Then call `self.validate()` at the end of `PreTrainedConfig.__init__` and emit each warning via the module logger. Add tests using `LlamaConfig` and `BertConfig` in `tests/test_configuration_common.py`.

```json
{
  "id": 5,
  "name": "add_config_validate_helper",
  "category": "ADD_DEP",
  "language": "python",
  "files_expected": ">1",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": true
}
```

---

### Task 6: `refactor_classification_functions`

**Category:** `REFACTOR_LOCAL`

**Prompt:**
> In `src/transformers/pipelines/text_classification.py`, the standalone functions `sigmoid` and `softmax` (lines 14–21) are defined at module level and operate on raw numpy arrays. Refactor them into a single `apply_activation(outputs, function_name: str)` function that dispatches to the appropriate implementation based on the `ClassificationFunction` enum. Ensure behavior is identical (same numerical results). Update all call sites within `TextClassificationPipeline.postprocess`. No public API change — the pipeline should behave exactly the same from the caller's perspective.

```json
{
  "id": 6,
  "name": "refactor_classification_functions",
  "category": "REFACTOR_LOCAL",
  "language": "python",
  "files_expected": "1",
  "dependency": "code-dependent",
  "requires_tests": false,
  "behavior_preserving": true
}
```

---

### Task 7: `refactor_rename_explicit_enum`

**Category:** `REFACTOR_API`

**Prompt:**
> The class `ExplicitEnum` in `src/transformers/utils/generic.py` is used by many modules across the codebase (`PaddingStrategy`, `TruncationStrategy`, `AggregationStrategy`, `ClassificationFunction`, etc.). Rename it to `DescriptiveEnum` to better reflect its purpose of providing descriptive error messages. Update the class definition, all internal imports, all subclass declarations, and the re-export in `src/transformers/utils/__init__.py`. Add a backward-compatible alias `ExplicitEnum = DescriptiveEnum` in `generic.py` with a deprecation warning. Verify no tests break.

```json
{
  "id": 7,
  "name": "refactor_rename_explicit_enum",
  "category": "REFACTOR_API",
  "language": "python",
  "files_expected": ">5",
  "dependency": "code-dependent",
  "requires_tests": false,
  "behavior_preserving": true
}
```

---

### Task 8: `harden_logging_env_var`

**Category:** `HARDEN`

**Prompt:**
> In `src/transformers/utils/logging.py`, the function `_get_default_logging_level()` reads the `TRANSFORMERS_VERBOSITY` environment variable but only validates against the `log_levels` dict keys. If someone sets `TRANSFORMERS_VERBOSITY=DETAIL` (uppercase), it silently falls back to the default level. Improve the validation: (1) make the comparison case-insensitive, (2) if the value doesn't match any valid level even after lowering, raise a clear warning listing all valid options. Add a test in `tests/utils/test_logging.py` that patches the environment variable with various casings and invalid values and asserts correct behavior.

```json
{
  "id": 8,
  "name": "harden_logging_env_var",
  "category": "HARDEN",
  "language": "python",
  "files_expected": "1-2",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": false
}
```

---

### Task 9: `fix_config_float_serialization`

**Category:** `FIX_LOCAL`

**Prompt:**
> In `src/transformers/configuration_utils.py`, the special float handling via `_FLOAT_TAG_KEY` / `_FLOAT_TAG_VALUES` supports `Infinity`, `-Infinity`, and `NaN`. However, when a config attribute is set to `float("-inf")` on the Python side and serialized via `to_json_string()`, it may not round-trip correctly because `json.dumps` does not handle `-inf` natively. Verify and fix the `to_json_string` and `to_dict` methods to ensure `float("inf")`, `float("-inf")`, and `float("nan")` all round-trip through JSON serialization and deserialization. Add focused unit tests that serialize and deserialize a config with these edge-case float values.

```json
{
  "id": 9,
  "name": "fix_config_float_serialization",
  "category": "FIX_LOCAL",
  "language": "python",
  "files_expected": "1-2",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": true
}
```

---

### Task 10: `docs_pipeline_registry_sync`

**Category:** `DOCS_TESTS`

**Prompt:**
> The `SUPPORTED_TASKS` dictionary in `src/transformers/pipelines/__init__.py` defines all available pipeline tasks and their aliases (e.g. `"sentiment-analysis"` → `"text-classification"`). Cross-reference this dictionary against the documentation page at `docs/source/en/main_classes/pipelines.md` and verify all tasks and aliases are documented. If any are missing or outdated, update the docs. Also ensure the test file `tests/pipelines/test_pipelines_common.py` has at least a smoke test for each registered task alias. Document any discrepancies you fix.

```json
{
  "id": 10,
  "name": "docs_pipeline_registry_sync",
  "category": "DOCS_TESTS",
  "language": "python",
  "files_expected": ">1",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": true
}
```

---

## Part 2 — Additive / Feature Tasks (10 tasks)

---

### Task 11: `add_model_size_estimator`

**Category:** `ADD_INDEP`

**Prompt:**
> Add a utility function `estimate_model_size(config: PreTrainedConfig) -> dict` in `src/transformers/utils/model_size.py` that estimates the total number of parameters and memory footprint (in MB, assuming float32) from a config object alone — without loading the model. Use `hidden_size`, `num_hidden_layers`, `intermediate_size`, `vocab_size`, `num_attention_heads` (with sensible defaults if missing). Return `{"total_params": int, "memory_mb_fp32": float, "memory_mb_fp16": float}`. Add standalone tests using `BertConfig` and `GPT2Config`.

```json
{
  "id": 11,
  "name": "add_model_size_estimator",
  "category": "ADD_INDEP",
  "language": "python",
  "files_expected": "2",
  "dependency": "independent",
  "requires_tests": true,
  "behavior_preserving": true
}
```

---

### Task 12: `add_pipeline_batch_progress`

**Category:** `ADD_DEP`

**Prompt:**
> Add an optional `show_progress` parameter (default `False`) to the base `Pipeline.__call__` method in `src/transformers/pipelines/base.py`. When enabled and the input is a list with more than one element, display a `tqdm` progress bar during inference. Use the existing `tqdm` import already available in the transformers utils (`from tqdm import auto as tqdm_lib`). Follow the existing `_sanitize_parameters` pattern for parameter plumbing. The feature should work for all pipeline subclasses without any subclass modifications. Add a test that verifies the parameter is accepted and the output is unchanged.

```json
{
  "id": 12,
  "name": "add_pipeline_batch_progress",
  "category": "ADD_DEP",
  "language": "python",
  "files_expected": "1-2",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": true
}
```

---

### Task 13: `add_fill_mask_top_p`

**Category:** `ADD_DEP`

**Prompt:**
> The `FillMaskPipeline` in `src/transformers/pipelines/fill_mask.py` currently supports `top_k` to limit predictions. Add a `top_p` (nucleus) parameter: after computing softmax over logits, keep only tokens whose cumulative probability mass reaches `top_p`, then return those sorted by score. Follow the same parameter flow pattern as `top_k` (`_sanitize_parameters` → `postprocess`). When both `top_k` and `top_p` are provided, apply `top_p` first, then truncate to `top_k`. Update the docstring and add tests in `tests/pipelines/test_pipelines_fill_mask.py`.

```json
{
  "id": 13,
  "name": "add_fill_mask_top_p",
  "category": "ADD_DEP",
  "language": "python",
  "files_expected": ">1",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": false
}
```

---

### Task 14: `add_config_frozen_mode`

**Category:** `ADD_DEP`

**Prompt:**
> Add a `freeze()` / `unfreeze()` mechanism to `PreTrainedConfig` in `src/transformers/configuration_utils.py`. After calling `config.freeze()`, any attempt to set an attribute should raise an `AttributeError` with a helpful message. Calling `config.unfreeze()` restores normal behavior. Implement this by overriding `__setattr__` and using a private `_frozen` flag. Ensure `from_pretrained` and `__init__` work correctly (config must not be frozen during construction). Add tests to `tests/test_configuration_common.py` that verify freeze/unfreeze semantics with both `BertConfig` and `LlamaConfig`.

```json
{
  "id": 14,
  "name": "add_config_frozen_mode",
  "category": "ADD_DEP",
  "language": "python",
  "files_expected": ">1",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": true
}
```

---

### Task 15: `add_tokenizer_stats`

**Category:** `ADD_INDEP`

**Prompt:**
> Add a function `compute_tokenization_stats(tokenizer, texts: list[str]) -> dict` in a new file `src/transformers/utils/tokenizer_stats.py`. Given a tokenizer and a list of texts, the function should return statistics: `{"total_tokens": int, "avg_tokens_per_text": float, "max_tokens": int, "min_tokens": int, "unk_token_count": int, "compression_ratio": float}` where compression ratio is `total_characters / total_tokens`. The function should work with any tokenizer that inherits from `PreTrainedTokenizerBase`. Add tests in `tests/utils/test_tokenizer_stats.py` that instantiate a `BertTokenizer` from a pretrained checkpoint.

```json
{
  "id": 15,
  "name": "add_tokenizer_stats",
  "category": "ADD_INDEP",
  "language": "python",
  "files_expected": "2",
  "dependency": "independent",
  "requires_tests": true,
  "behavior_preserving": true
}
```

---

### Task 16: `add_qa_pipeline_no_answer`

**Category:** `ADD_DEP`

**Prompt:**
> The `QuestionAnsweringPipeline` in `src/transformers/pipelines/question_answering.py` returns answers but does not natively indicate when the model's best answer is essentially "no answer" (i.e. when the best span is the `[CLS]` token or has very low confidence). Add a `handle_impossible_answer` parameter (default `False`) to the pipeline. When enabled, include an additional candidate `{"answer": "", "score": <cls_score>, "start": 0, "end": 0}` in the results. Follow the existing `top_k` parameter flow. Update the class docstring. Add tests in `tests/pipelines/test_pipelines_question_answering.py`.

```json
{
  "id": 16,
  "name": "add_qa_pipeline_no_answer",
  "category": "ADD_DEP",
  "language": "python",
  "files_expected": ">1",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": false
}
```

---

### Task 17: `add_generation_stop_strings`

**Category:** `ADD_DEP`

**Prompt:**
> The `TextGenerationPipeline` in `src/transformers/pipelines/text_generation.py` relies on `stopping_criteria` for early stopping but does not expose a simple `stop_strings` parameter at the pipeline level. Add a `stop_strings: list[str] | None` parameter that, when provided, creates a custom `StoppingCriteria` under the hood (decode partial output, check for substring match) and appends it to any existing stopping criteria. Follow the parameter plumbing pattern used by `max_new_tokens`. Add tests in `tests/pipelines/test_pipelines_text_generation.py`.

```json
{
  "id": 17,
  "name": "add_generation_stop_strings",
  "category": "ADD_DEP",
  "language": "python",
  "files_expected": ">1",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": false
}
```

---

### Task 18: `add_auto_model_list_command`

**Category:** `ADD_INDEP`

**Prompt:**
> Add a CLI command `transformers-cli list-models` (or extend the existing CLI in `src/transformers/cli/`) that reads the `MODEL_MAPPING_NAMES` from `src/transformers/models/auto/modeling_auto.py` and prints a formatted table of all registered model types with their class names. Support optional `--filter <pattern>` (regex) and `--format {table,json,csv}` flags. Do not modify any existing CLI commands. Add a test in `tests/test_cli.py` (or a new file) that invokes the command programmatically and checks the output.

```json
{
  "id": 18,
  "name": "add_auto_model_list_command",
  "category": "ADD_INDEP",
  "language": "python",
  "files_expected": "2-3",
  "dependency": "independent",
  "requires_tests": true,
  "behavior_preserving": true
}
```

---

### Task 19: `fix_multi_padding_truncation_conflict`

**Category:** `FIX_MULTI`

**Prompt:**
> When both `padding=True` and `truncation=True` are passed to a tokenizer's `__call__` method with a batch of varying-length sequences and `max_length` is set lower than the longest sequence, the interaction between `PaddingStrategy` and `TruncationStrategy` in `src/transformers/tokenization_utils_base.py` can produce unexpected results if `return_overflowing_tokens=True` is also set — the overflow tokens get padded to `max_length` which is semantically wrong. Trace the issue through `_get_padding_truncation_strategies`, fix the logic so overflow tokens are returned unpadded, and update the tests in `tests/test_tokenization_common.py` to cover this combined-flag scenario.

```json
{
  "id": 19,
  "name": "fix_multi_padding_truncation_conflict",
  "category": "FIX_MULTI",
  "language": "python",
  "files_expected": ">1",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": false
}
```

---

### Task 20: `refactor_pipeline_data_formats`

**Category:** `REFACTOR_LOCAL`

**Prompt:**
> In `src/transformers/pipelines/base.py`, the classes `CsvPipelineDataFormat`, `JsonPipelineDataFormat`, and `PipedPipelineDataFormat` all inherit from `PipelineDataFormat` and share a lot of similar boilerplate in their `save` and `save_binary` methods. Refactor the three classes to extract shared logic into the base class `PipelineDataFormat` (e.g. file-opening, error handling, binary saving) while keeping the format-specific serialization in the subclasses. The public API (`save`, `save_binary`, `from_str`) should remain identical. Add or update tests in `tests/pipelines/` that verify all three formats still produce the same output after refactoring.

```json
{
  "id": 20,
  "name": "refactor_pipeline_data_formats",
  "category": "REFACTOR_LOCAL",
  "language": "python",
  "files_expected": "1-2",
  "dependency": "code-dependent",
  "requires_tests": true,
  "behavior_preserving": true
}
```

---

## Summary Table

| # | Name | Category | Files | Dependency | Tests | Behavior Preserving |
|---|------|----------|-------|------------|-------|---------------------|
| 1 | `fix_strtobool_none_crash` | `FIX_LOCAL` | 1–2 | code-dependent | yes | no |
| 2 | `fix_aggregation_offset_mismatch` | `FIX_MULTI` | >1 | code-dependent | yes | no |
| 3 | `add_config_diff_utility` | `ADD_INDEP` | 2 | independent | yes | yes |
| 4 | `add_pipeline_confidence_threshold` | `ADD_DEP` | >1 | code-dependent | yes | no |
| 5 | `add_config_validate_helper` | `ADD_DEP` | >1 | code-dependent | yes | yes |
| 6 | `refactor_classification_functions` | `REFACTOR_LOCAL` | 1 | code-dependent | no | yes |
| 7 | `refactor_rename_explicit_enum` | `REFACTOR_API` | >5 | code-dependent | no | yes |
| 8 | `harden_logging_env_var` | `HARDEN` | 1–2 | code-dependent | yes | no |
| 9 | `fix_config_float_serialization` | `FIX_LOCAL` | 1–2 | code-dependent | yes | yes |
| 10 | `docs_pipeline_registry_sync` | `DOCS_TESTS` | >1 | code-dependent | yes | yes |
| 11 | `add_model_size_estimator` | `ADD_INDEP` | 2 | independent | yes | yes |
| 12 | `add_pipeline_batch_progress` | `ADD_DEP` | 1–2 | code-dependent | yes | yes |
| 13 | `add_fill_mask_top_p` | `ADD_DEP` | >1 | code-dependent | yes | no |
| 14 | `add_config_frozen_mode` | `ADD_DEP` | >1 | code-dependent | yes | yes |
| 15 | `add_tokenizer_stats` | `ADD_INDEP` | 2 | independent | yes | yes |
| 16 | `add_qa_pipeline_no_answer` | `ADD_DEP` | >1 | code-dependent | yes | no |
| 17 | `add_generation_stop_strings` | `ADD_DEP` | >1 | code-dependent | yes | no |
| 18 | `add_auto_model_list_command` | `ADD_INDEP` | 2–3 | independent | yes | yes |
| 19 | `fix_multi_padding_truncation_conflict` | `FIX_MULTI` | >1 | code-dependent | yes | no |
| 20 | `refactor_pipeline_data_formats` | `REFACTOR_LOCAL` | 1–2 | code-dependent | yes | yes |

---

## Distribution Check

| Category | Target % | Actual Count | Actual % |
|----------|----------|-------------|----------|
| `FIX_LOCAL` | 20% | 2 | 10% |
| `FIX_MULTI` | 20% | 2 | 10% |
| `ADD_INDEP` | 15% | 4 | 20% |
| `ADD_DEP` | 15% | 6 | 30% |
| `REFACTOR_LOCAL` | 10% | 2 | 10% |
| `REFACTOR_API` | 10% | 1 | 5% |
| `HARDEN` | 5% | 1 | 5% |
| `DOCS_TESTS` | 5% | 1 | 5% |

> Part 2 intentionally skews toward `ADD_*` categories (additive functionality focus as requested). Part 1 alone closely follows the target ratio.

---

## Metadata Schema (JSON)

Every task can be serialized to this schema for dataset tracking:

```json
{
  "id": "<int>",
  "name": "<snake_case_name>",
  "category": "<FIX_LOCAL|FIX_MULTI|ADD_INDEP|ADD_DEP|REFACTOR_LOCAL|REFACTOR_API|HARDEN|DOCS_TESTS>",
  "language": "python",
  "files_expected": "<1|1-2|2|2-3|>1|>5>",
  "dependency": "<code-dependent|independent>",
  "requires_tests": true,
  "behavior_preserving": "<true|false>",
  "target_files": ["<list of primary files involved>"],
  "difficulty": "<easy|medium|hard>"
}
```
