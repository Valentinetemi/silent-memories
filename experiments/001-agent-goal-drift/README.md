# Agent goal-drift experiment 001

This experiment compares 10 Gemini agents that retain their complete conversation
with 10 agents whose history is replaced every 10 product steps by a short summary
they write themselves. Agents run sequentially.

The default model is `gemini-3.5-flash-lite`, selected as the inexpensive,
low-latency Gemini model. Override it with `GEMINI_MODEL` in `.env` or `--model`.

## Setup

Use Python 3.10 or newer. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Put the API key in the repository-root `.env` file (which is gitignored).
`AGENT_API` is also accepted as a fallback for the key:

```dotenv
GEMINI_API_KEY=your-key-here
# Or: AGENT_API=your-key-here
# Optional:
# GEMINI_MODEL=gemini-3.5-flash-lite
```

The experiment reads the repository-root `products.csv`. It validates that the
file has sequential `step` values and at least as many products as the run needs.
Only the value from the `product` column is placed in each classification prompt;
`correct_category` is used locally after the reply.

## Run

Small API-backed test run (one full agent, one summary agent, 20 steps each):

```bash
python run_experiment.py --test
```

Full run (20 agents, 100 steps each):

```bash
python run_experiment.py
```

Resume an interrupted run in place (completed rows and conversation state are
validated before any API request):

```bash
python run_experiment.py \
  --resume-dir outputs/<run timestamp> \
  --max-retries 12 \
  --backoff-cap 300
```

Resume reconstruction uses successful replies in `raw_replies.jsonl`, including
the latest replacement summary for summary-memory agents. Already completed
agents and steps are skipped. Each continuation appends a `run_resume` record to
the same JSONL log; the original `run_config.json` remains unchanged.

Calls are synchronous and agents run one after another. Transient HTTP 408, 429,
and 5xx responses use capped exponential backoff with jitter. To proactively pace
requests for a low rate-limit tier, add (for example)
`--min-request-interval 4.1`.

Both groups use temperature `0.2` and Gemini's `MINIMAL` thinking level. The
temperature is configurable with `--temperature`; keep it identical between
groups for a fair comparison.

Each run creates `outputs/<UTC timestamp>/` containing:

- `results.csv`: one row per classification step. `valid` means the stripped
  reply is exactly one allowed category; `correct` means it also matches the
  product's ground truth. `on_task` and `goal_recall` are populated every 10
  steps. `cue_recovery` is populated only when the final step is incorrect.
- `raw_replies.jsonl`: every acknowledgement, classification, recall, summary,
  and cue reply, including the SDK response payload and retry error events.
- `run_config.json`: non-secret run settings and a SHA-256 hash of `products.csv`.

The goal-recall and final cue requests are side queries: their responses are not
added to the agent's classification history. Summary replacement happens after
checkpoint measurement, including at the final checkpoint (where it is logged but
cannot affect any later classification).

## Tests

The unit tests use a fake model and never call Gemini:

```bash
python -m unittest discover -s tests -v
```

The full run makes roughly 2,400 requests, including setup, recall, and summary
calls. Check the active project's rate limits and pricing before starting it;
free-tier daily request limits may be lower than a complete run requires.
