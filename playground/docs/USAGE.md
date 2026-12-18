# Usage Guide

> Historical controls for the server prototype. See the [browser guide](../../docs/inference.md#browser) for the current Playground and Compare experience.

Complete reference for all controls in the LifeLM Research Playground.

## Configuration Controls

All controls are derived from `/config/schema` and organized by category.

### Sampling

| Control | Type | Range | Default | Inert When |
|---------|------|-------|---------|------------|
| Temperature | float | 0.0 – 2.0 | 0.0 | — |
| Top-k | int | 1 – 16384 | null | temperature = 0 |
| Top-p (nucleus) | float | 0.0 – 1.0 | 1.0 | temperature = 0 |
| Min-p | float | 0.0 – 1.0 | 0.0 | temperature = 0 |
| Eta | float | 0.0 – 1.0 | 0.0 | temperature = 0 |
| Typical-p | float | 0.0 – 1.0 | 1.0 | temperature = 0 |
| Seed | int | -2^63 – 2^63-1 | 42 | temperature = 0 |
| Randomize seed | bool | — | false | — |

### Generation

| Control | Type | Range | Default | Inert When |
|---------|------|-------|---------|------------|
| Max new tokens | int | 0 – 160 | 96 | — |
| Min new tokens | int | 0 – 160 | 0 | — |
| Candidate count | int | 1 – 2 | 1 | candidate_count = 1 |
| Quality retry | bool | — | false | — |

### Repetition

| Control | Type | Range | Default | Inert When |
|---------|------|-------|---------|------------|
| Repetition penalty | float | 1.0 – 2.0 | 1.12 | penalty = 1.0 or window = 0 |
| Repetition window | int | 1 – 2048 | 64 | penalty = 1.0 |
| Repetition scope | enum | generated / context | generated | penalty = 1.0 |
| Repetition guard | bool | — | true | — |
| Repetition threshold | int | 2 – 10 | 3 | short_cycle_detection = false |
| Short cycle detection | bool | — | false | — |
| Sentence repetition threshold | int | 0 – 10 | 0 | threshold = 0 |
| No-repeat n-gram | int | 0 – 10 | 0 | n-gram = 0 |
| Frequency penalty | float | 0.0 – 2.0 | 0.0 | penalty = 0.0 |
| Presence penalty | float | 0.0 – 2.0 | 0.0 | penalty = 0.0 |

### Stopping

| Control | Type | Range | Default | Inert When |
|---------|------|-------|---------|------------|
| EOS stopping | bool | — | true | — |
| Custom stop strings | string[] | max 4, max 32 chars | [] | — |
| Custom stop tokens | int[] | max 64 tokens | [] | — |
| Role delimiter stopping | bool | — | false | — |
| Soft stop tokens | int | 1 – 160 | null | soft_stop = null |
| Stop string display | enum | include / trim / remove | include | stop_strings empty |

### Prompt

| Control | Type | Range | Default | Inert When |
|---------|------|-------|---------|------------|
| Prompt mode | enum | chat / completion / few_shot / raw | chat | — |
| System prefix | string | max 400 chars | "" | — |
| User prefix | string | max 64 chars | "User: " | — |
| Assistant prefix | string | max 64 chars | "Assistant: " | — |
| Assistant prefix final | string | max 64 chars | "Assistant: " | — |
| Turn separator | string | max 64 chars | "\n" | — |
| Answer prefix | string | max 64 chars | "" | — |
| Raw continuation | bool | — | false | — |
| Few-shot examples | array | max 3 pairs, 400 chars each | [] | prompt_mode ≠ few_shot |

### Model

| Control | Type | Range | Default | Inert When |
|---------|------|-------|---------|------------|
| Native only mode | bool | — | false | — |
| Calculator enabled | bool | — | true | — |
| Lookup enabled | bool | — | true | — |
| Auto routing | bool | — | true | native_only = true |
| Explicit calculator command | bool | — | true | calculator = false |
| Calculator decimal precision | int | 10 – 100 | 34 | calculator = false |
| Calculator rounding mode | enum | ROUND_HALF_EVEN / etc | ROUND_HALF_EVEN | calculator = false |
| Lookup BM25 k1 | float | 0.0 – 3.0 | 1.2 | lookup = false |
| Lookup BM25 b | float | 0.0 – 1.0 | 0.75 | lookup = false |
| Lookup top-k | int | 1 – 5 | 3 | lookup = false |
| Lookup chunk size | int | 32 – 512 | 128 | lookup = false |
| Lookup chunk overlap | int | 0 – 256 | 32 | lookup = false |
| Min relevance threshold | int | 0 – 100 | 0 | lookup = false |
| Max quoted passages | int | 1 – 5 | 3 | lookup = false |
| Max evidence tokens | int | 1 – 1024 | 384 | lookup = false |

### Diagnostics

| Control | Type | Range | Default | Inert When |
|---------|------|-------|---------|------------|
| Collect token IDs | bool | — | false | — |
| Collect probabilities | bool | — | false | — |
| Collect top-k | int | 0 – 10 | 0 | top_k = 0 |
| Collect entropy | bool | — | false | — |
| Diagnostic steps | int | 1 – 16 | 8 | probs/entropy/top_k disabled |

### Logits

| Control | Type | Range | Default | Inert When |
|---------|------|-------|---------|------------|
| Logit bias | object | max 16 entries | {} | — |
| Banned tokens | int[] | max 64 | [] | — |
| Allowed tokens | int[] | max 64 | [] | — |
| Forced first token | int | 1 – 16383 | null | — |
| Forced token IDs | int[] | max 64 | [] | — |
| Forced answer prefix | string | — | null | — |
| Answer options | string[] | max 4, 200 chars each | [] | — |

### Context

| Control | Type | Range | Default | Inert When |
|---------|------|-------|---------|------------|
| Effective context | int | 1 – 2048 | 2048 | — |
| Context budget | int | — | 384 | unavailable |
| Input truncation | enum | error / truncate | error | — |
| Output reservation | int | 0 – 2048 | 96 | — |

---

## Presets

| Preset | Overrides | Use Case |
|--------|-----------|----------|
| `default_optimized` | {} | Production default |
| `native_baseline` | repetition_penalty=1.0, repetition_guard=false, native_only_mode=true | Baseline comparison |
| `extended_optimized` | max_new_tokens=160 | Longer generation |
| `stochastic_exploration` | temperature=0.72, top_p=0.9 | Creative generation |
| `repetition_resistant` | no_repeat_ngram_size=3 | Reduce repetition |
| `deterministic_tools` | tools_only_mode=true | Only calculator/lookup |
| `retrieval_assisted` | lookup_synonyms=true, lookup_phrase_weight=1, lookup_coverage_weight=1 | Enhanced lookup |
| `experimental_int8` | precision=int8_dynamic | Quantization test |
| `research_inspection` | collect_token_ids=true, collect_probabilities=true, collect_top_k=5 | Full diagnostics |

---

## Provenance Types

Every generated segment has a `provenance` field:

| Provenance | Meaning | Color |
|------------|---------|-------|
| `native` | Model-generated tokens | Green |
| `calculator` | Exact math result | Blue |
| `lookup` | Retrieved evidence | Yellow |
| `forced` | Externally forced tokens | Red |
| `mixed` | Multiple sources | Purple |

---

## Compare Mode

- **Two panes** (A and B), each with independent model/preset/config
- **Linked settings**: Toggle to sync config between panes
- **Shared prompt**: Toggle to use same input for both panes
- **Sequential execution**: Panes run one at a time (stated plainly in UI)
- **Independent histories**: Each pane maintains own conversation
- **Per-pane cancel**: Stop individual pane without affecting other

---

## Configuration Import/Export

### Export
- Click "Export" button
- Downloads `lifelm-config-<timestamp>.json`
- Format: `lifelm-config/1`
- Includes: preset, config, timestamp

### Import
- Click "Import" button
- Select `.json` file with `lifelm-config/1` format
- Validates against schema
- Applies preset + config overrides

### Reset
- Click "Reset" button
- Restores locked production defaults
- Clears preset selection

---

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Enter` | Submit prompt (Shift+Enter for newline) |
| `Esc` | Stop generation |
| `Tab` | Navigate between controls |
| `Space` | Toggle checkboxes |
| `↑/↓` | Adjust number inputs |
| `?` | Show help tooltip (on focus) |

---

## Accessibility

- **Keyboard complete**: All controls reachable via Tab
- **Focus visible**: Clear focus indicators
- **ARIA live**: Streaming text announced
- **Contrast**: WCAG AA minimum
- **Reduced motion**: Respects `prefers-reduced-motion`
- **Labels**: All inputs have associated labels
- **Error announcements**: Role="alert" for errors

---

## Mobile / Responsive

- **Minimum width**: 360px
- **Stacked layout**: Sidebar collapses on mobile
- **Touch targets**: Minimum 44×44px
- **Viewport**: Scales to device width

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Model unavailable" | Model not provisioned or not approved |
| "Queue full" | Wait for active generation to complete |
| "Rate limited" | Wait for per-IP limit to reset |
| "Validation failed" | Check config against `/config/schema` |
| "Run not found" | Run expired (>120s after completion) |
| "Wrong secret" | Secret must match creation response exactly |