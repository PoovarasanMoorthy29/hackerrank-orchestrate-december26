# Campaign Planning Agent & Independent Evaluator

Solution for **HackerRank Orchestrate · December 2026 ("Are the Campaigns Working?")**.

## Architecture

- **`main.py`** — CLI entrypoint with thread-safe progress logging, 30s heartbeat monitoring, persistent JSONL checkpointing (`flush` + `fsync`), `output.partial.csv` visibility, `--resume` (with validated trace recovery), fatal quota/auth fast-stop, graceful `Ctrl+C` (`exit 130`), and atomic `output.csv` generation.
- **`src/data_store.py` & `src/models.py`** — Read-only SQLite/CSV/brief loader and Pydantic v2 entity models.
- **`src/temporal.py`** — Strict `reported_on <= as_of` temporal filtering, restatement tie-breaking, settlement vs. `decision_deadline` classification, and active vs. advisory `ad_limits`.
- **`src/metrics_engine.py`** — Deterministic primary (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`) and secondary metric calculations across pooled deliveries and A/B arms.
- **`src/allocator.py` & `src/rule_extractor.py`** — Deterministic budget solver respecting scope/ad caps, `remaining_capacity`, secondary limits, indivisible reservation blocks, creative compliance exclusions, and test cost/deadline feasibility.
- **`src/media_inspector.py`** — Selective creative/video inspection (`ffprobe` + `ffmpeg` keyframe extraction + Gemini Vision) with disk caching and video segment retention/CTA analytics.
- **`src/agent.py` & `src/validator.py`** — Google Gen AI (`google-genai`) structured output synthesis + targeted validation/repair loop (max 2 repairs) with deterministic locking of `allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`, and test feasibility numbers.
- **`src/telemetry.py` & `src/checkpoint.py`** — Thread-safe token/cost accounting, secret redaction, atomic per-case trace writing, and JSONL checkpoint persistence.
- **`evaluation/evaluator.py` & `evaluation/main.py`** — Independent offline three-pillar evaluator producing `evaluation/evaluation.md`.

## Setup

1. Ensure Python 3.11+ (tested on Python 3.14.4) and `ffmpeg` / `ffprobe` are installed.
2. From the repository root (with `dataset/` present), create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r code/requirements.txt
```

3. Configure credentials at the repository root (see `code/.env.example`):

```bash
cp code/.env.example .env
# Edit .env and set GEMINI_API_KEY
```

## Reproducing `output.csv`

Run the full 500-case scored pipeline from the repository root:

```bash
PYTHONPATH=code .venv/bin/python -u code/main.py --mode scored --model gemini-3.5-flash-lite --workers 1
```

If interrupted or rate-limited by Gemini Free Tier quotas, resume from checkpoints and validated traces:

```bash
PYTHONPATH=code .venv/bin/python -u code/main.py --mode scored --model gemini-3.5-flash-lite --workers 1 --resume
```

## Running the Evaluator and Tests

Run the offline three-pillar evaluator against `output.csv`:

```bash
PYTHONPATH=code .venv/bin/python -u code/evaluation/main.py --mode scored
```

Run the automated test suite (no live Gemini calls):

```bash
.venv/bin/pytest -v code/tests/
```

## How Comparisons Are Used

- **Visible A/B tests (`ab_tests.sqlite`)** are filtered strictly to `reported_on <= as_of`, joined to `delivery_report`, `outcome_reports`, and `secondary_reports`, and pooled by `arm_id`.
- **Confounded multi-factor tests** (`changed_element` varying multiple elements simultaneously) are flagged so synthesis cannot attribute lift to a single isolated factor.
- **Pending/unsettled arms** (e.g., `ab-test_58` settling after `decision_deadline`) remain `status: "analyzed"` per `dataset/output_json.md`, report confirmed arm metrics, mark unsettled arm metrics as `pending`/`null`, and prohibit claiming a conclusive winner.
- **Proposed follow-up tests** specify `arms`, a single `varied` element, `held_fixed` controls, `decision_rule`, and deterministic `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` values when test pricing/timing parameters are present.

## How the Evaluator Reviews Decisions

`evaluation/evaluator.py` independently re-queries the read-only SQLite databases and CSVs (zero LLM calls) across three pillars:

1. **Pillar 1 — Evidence Retrieval:** Verifies campaign brief/case citation, complete eligible `(scope_id, ad_id)` coverage in `decision_metrics_json`, zero post-`as_of` (`reported_on > as_of`) leakage across CSV cells and traces, valid `evidence_refs_json` IDs, and peer benchmark citation when requested.
2. **Pillar 2 — Reasoning & Comparison:** Independently recomputes primary and secondary metrics (including projected reservation metrics and null unsettled values), checks visible A/B test coverage, flags invalid causal isolation or conclusive claims on unsettled arms, validates video timestamp bounds, verifies test feasibility math, and checks rationale completeness.
3. **Pillar 3 — Client Constraints:** Reconciles `allocations_json + unallocated_budget_usd == budget_usd`, enforces scope/ad spend caps and `remaining_capacity`, verifies eligible non-blocked placements, enforces confirmed passing secondary limits, and validates optimal ranking and indivisible reservation blocks.

## Costs & Reproducibility Notes

- **Scored run usage (`evaluation/usage_report.md`):** 500 requests processed via `google / gemini-3.5-flash-lite`, 1,016 model calls, 3,574,086 input tokens (18,207 cached), 432,008 output tokens, 4,006,094 total tokens, estimated total cost **$0.396634** ($0.000793/request).
- **Determinism vs. nondeterminism:** Numeric allocations, unallocated budgets, primary/secondary decision metrics, spend caps, and test feasibility calculations are 100% deterministic (`temperature=0.0` is also set on all Gemini calls). Minor phrasing differences in `rationale`, `creative_recommendations`, `comparisons` prose, and `evidence_refs` selection can occur across LLM runs due to model-side sampling nondeterminism and media vision cache state, while all structural and numeric invariants remain deterministically locked and validated.
