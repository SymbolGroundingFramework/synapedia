# Synapedia Microgloss Generation Specification v3.2

## Status
**Source-aware 10-component rubric with Wikipedia title pattern exploitation.**
**Score: 7.09/10.00 (v3.2 rubric) | Collisions: 1.0% | Per-source: wiki=7.10, wikt=6.85, wn=7.40**

**Current best params (hill-climbed with v3.2 rubric):**
```
max_tokens: 9, min_tokens: 5, uniqueness_weight: 0.58,
readability_weight: 0.20, min_token_length: 1, freq_weight_enabled: True
```

## 1. Purpose

Generate compact, human-readable, disambiguating identifiers ("microglosses")
for every entry in the Synapedia knowledge graph. Each microgloss must uniquely
identify a word sense while remaining intelligible to a human reader.

## 2. Architecture

Five scripts form a pipeline:

```
freq_index.py          -- Term frequency index (rare = high weight)
gloss_gen.py           -- Core generator + source-specific extraction + title patterns
rubric.py              -- 10-component source-aware scorer
optimiser.py           -- Simulated-annealing parameter tuner
run_microgloss.py      -- Orchestrator / CLI
```

## 3. Source-Specific Strategies

### 3.1 Wikipedia (78% of data, ~6M entries)
- **Gloss style**: Long descriptive text, 341 chars avg
- **Strategy**: Standard token extraction from gloss
- **Works well**: Yes, produces rich discriminative tokens

### 3.2 Wiktionary (19% of data, ~1.5M entries)
- **Gloss style**: Short formulaic text, 44 chars avg
- **Formula breakdown**:
  - `plural of X` (24.7%)
  - `... of X (other)` (25.5%)
  - `verb inflection` (10.6%)
  - `alternative form of X` (6.2%)
  - `archaic/obsolete form of X` (0.6%)
  - `misspelling of X` (0.4%)
  - `comparative/superlative` (0.4%)
  - Other definitions (31.5%)
- **Strategy**: Detect formula patterns; extract grammatical category
  (`plural`, `alternative`, `archaic`, etc.) as a structural token
- **Example**: `plural of finite state machine` -> `machine_plural_finite`

### 3.3 WordNet (2.4% of data, ~185K entries)
- **Gloss style**: Short definitions, 60 chars avg
- **Strategy**: Extract gloss tokens + synonyms from `synonyms_json` column
- **Example**: `schema` -> `representation_organization_information`

## 4. Core Algorithm

### 4.1 Token Selection Pipeline

```
entry
  |
  extract_candidates(entry)   <- source-specific
  |
  filter: remove lemma, stopwords, short tokens
  |
  cascade min_token_length: if too few at N, try N-1, N-2, ... 1
  |
  score each candidate: 0.5*freq_weight + 0.3*len + 0.2*uniqueness
  |
  select top N (polysemy-aware: N = max(min_tokens, min(max_tokens, 2+polysemy)))
  |
  join with "_" -> microgloss
  |
  detect collisions within lemma groups -> resolve
```

### 4.2 Frequency Weighting

| Percentile | Weight | Label |
|---|---|---|
| < 0.05% | 3.0 | Very rare: best discriminators |
| 0.05-0.5% | 2.0 | Rare: excellent |
| 0.5-2% | 1.5 | Uncommon: good |
| 2-10% | 1.0 | Moderate: adequate |
| 10-30% | 0.5 | Common: weak |
| >= 30% | 0.1 | Very common: poor |

### 4.3 Collision Resolution

If two entries with the same lemma receive the same microgloss:
1. Append the shortest non-overlapping token from each entry's gloss
2. If still colliding, append a 4-char SHA-256 hash

## 5. Quality Scoring (v3.2 Rubric)

### 5.1 Components (10 total, source-weighted)

Each source (Wikipedia, Wiktionary, WordNet) has its own weight profile.
See `rubric.py` header for full details and rationale.

| Component | Wikipedia | Wiktionary | WordNet | What it measures |
|---|---|---|---|---|
| specificity | 0.18 | 0.15 | **0.25** | Penalises generic/function words |
| pos_balance | 0.08 | 0.10 | 0.10 | Rewards noun+other mix |
| within_group_sep | 0.18 | **0.25** | **0.25** | Tokens unique vs sibling senses |
| template_fitness | 0.12 | 0.15 | 0.05 | Microgloss tokens match domain patterns |
| readability | 0.06 | **0.12** | 0.12 | Penalises extreme token lengths/counts |
| uniqueness | 0.03 | 0.05 | 0.05 | Ratio of unique tokens |
| date_presence | **0.12** | 0.02 | 0.02 | Rewards dates in microgloss (v3.1) |
| descriptor_structure | **0.15** | 0.02 | 0.02 | Rewards Napoleon pattern (v3.1) |
| token_diversity | 0.05 | 0.07 | 0.07 | Frequency-weight variation (v3.1) |
| redundancy | 0.03 | 0.07 | 0.07 | Penalises near-duplicate tokens (v3.1) |

### 5.2 Scoring Formula

```
score = sum(component * weight for each component) * 10.0
if collision: score *= 0.5
clamp(0.0, 12.0)
```

### 5.3 Score Interpretation

| Range | Meaning |
|---|---|
| 8-10 | Excellent — well-disambiguated, good structure |
| 6-8 | Good — adequate disambiguation |
| 4-6 | Below average — generic or poorly structured |
| 2-4 | Poor — mostly generic tokens, no structure |
| 0-2 | Very poor — empty or hash-fallback |

### 5.4 Optimised Parameters

| Parameter | Default | Optimised | Range |
|---|---|---|---|
| max_tokens | 4 | **9** | [2, 10] |
| min_tokens | 2 | **5** | [1, 5] |
| uniqueness_weight | 0.4 | 0.58 | [0.05, 0.8] |
| readability_weight | 0.2 | **0.20** | [0.05, 0.8] |
| min_token_length | 2 | **1** | [1, 6] |
| freq_weight_enabled | true | true | true/false |

## 6. Non-ASCII Character Policy

Non-ASCII characters are allowed and preserved. All text is normalised to
Unicode NFC form. Umlauts, diacritics, and other scripts are preserved.

## 7. Files

| File | Purpose |
|---|---|
| `freq_index.py` | Term frequency index builder |
| `gloss_gen.py` | Core generator + source-specific extraction + title patterns |
| `rubric.py` | 10-component source-aware scorer (v3.2) |
| `optimiser.py` | Simulated-annealing parameter tuner |
| `run_microgloss.py` | Orchestrator / CLI |
| `temp_db.py` | In-memory SQLite for two-pass differential generation |
| `generic_tokens.json` | ~1,129 generic/function words for specificity scoring |
| `SPECIFICATION_v2.md` | This document |
