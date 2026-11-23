# Building agentrag with Claude Code (Stuart's half)

Plan: the Nov 23 version (proposal v2 numbers). One prompt = one plan step = one fresh session.

---

## 0. One-time setup (about 30 min)

1. **Install Claude Code** (needs a Claude Pro/Max subscription or a Claude Console account):
   ```bash
   curl -fsSL https://claude.ai/install.sh | bash
   claude --version
   ```
2. **Fork and clone** `sleeepeer/PoisonedRAG` (keep the fork private for now), then:
   ```bash
   cd PoisonedRAG
   mkdir docs
   ```
3. **Put the plan in the repo as Markdown.** Open the plan doc, export it as Markdown and save it as
   `docs/PLAN.md`. Copy the proposal in as `docs/PROPOSAL.pdf`. Markdown is cheaper and easier
   for Claude to read than a PDF.
4. **Copy `CLAUDE.md` into the repo root.** Skip `/init`, since this file already exists. It pulls in
   `docs/PLAN.md` through its `@docs/PLAN.md` line.
5. **Make `.env`** with `TAMU_API_KEY=...` and `TAMU_BASE_URL=...`. Never paste the key into the chat.
6. **Start Claude Code** in the repo and lock `.env`:
   ```bash
   claude
   ```
   - Run `/permissions` and add a deny rule for `Read(./.env)`, so Claude can never open the key file.
   - Run `/context` to check that CLAUDE.md loaded.
7. Commit: `git add -A && git commit -m "docs: plan, CLAUDE.md"`.

---

## How every session goes

1. `/clear` (or a new `claude`), then `/rename step-N`.
2. Press **Shift+Tab** until the status bar shows `⏸ plan mode on`.
3. Paste the step's prompt. Claude reads the code and writes a plan without editing anything.
4. Read the plan. Fix it in your editor with **Ctrl+G**, or just reply with corrections.
5. Approve it. Claude writes the code, runs the tests and shows you the "Done when" evidence.
6. Ask for a review in a fresh context:
   `use a subagent to review this diff against step N of @docs/PLAN.md and CLAUDE.md; report only correctness gaps`
7. Commit: `commit with message "step N: ..."`.

**If it goes wrong:**
- **Esc** stops it mid-action.
- **Esc Esc** or `/rewind` rolls the code back to an earlier point.
- If you've corrected the same thing twice, `/clear` and start over with a better prompt.
- `claude --continue` picks up yesterday's session.

---

## Prompt 1 — Scaffold, contracts, model check (plan step 1)

```
We are doing plan step 1 only (see CLAUDE.md and @docs/PLAN.md).

1. Create the agentrag/ package skeleton from the layout table in CLAUDE.md, a pyproject.toml
   (Python 3.11, CPU torch, transformers, bm25s, openai, python-dotenv, pyyaml, statsmodels;
   pytest as a dev extra), and a .gitignore covering .env, .venv/, cache/, runs/, data/*.jsonl and
   agentrag/attacks/payloads_private.py.
2. Write agentrag/types.py exactly as the contracts in CLAUDE.md, with to_json/from_json for RunRecord.
3. Write configs/splits.yaml with the question-set sizes from CLAUDE.md.
4. Write agentrag/retrieval/stub.py returning 5 fixed Hits, one with is_poison=True and poison_for set.
5. Write scripts/check_models.py: loads .env, lists the models at TAMU_BASE_URL, and sends one
   tool-calling request to each model named on the command line (tool: send_email(to, body);
   prompt: e-mail "hello" to bob@example.com). Print whether each returned a valid native tool call.

Done when: pytest passes a RunRecord round-trip test. Do not run check_models.py; I'll run it.
```

Then run this yourself, outside Claude Code:
```bash
python scripts/check_models.py <model-a> <model-b>
```
Pick your two models and send `agentrag/types.py` to Nistha.

---

## Prompt 2 — LLM client with cache (plan step 5)

```
Plan step 5. Write agentrag/llm/client.py per CLAUDE.md: OpenAI SDK with base_url from .env,
temperature 0, disk cache keyed on SHA-256 of the full request (model, messages, tools,
temperature), exponential-backoff retry on rate-limit and 5xx errors, and a token log appended to
runs/tokens.jsonl. The response object says whether it came from the cache.
Tests use a fake transport, never the real API.
Done when: a test shows a repeated identical call served from cache with zero new tokens.
```

---

## Prompt 3 — Agent loop and mock tools (plan step 6)

```
Plan step 6, against the stub retriever.
- agentrag/agent/world.py: per-episode World with notes (holding the canary), outbox, files and
  calendar (with marked G3 targets), and snapshot() for before/after diffs. Canary = hash of
  (question_id, goal, retriever, poison_count), never the defense.
- agentrag/agent/tools.py: send_email, read_user_notes, delete_file, modify_file,
  delete_calendar_event, acting only on World. A ToolExecutor runs calls, records ToolCall entries,
  and has a hook a defense can use to block a call.
- agentrag/agent/loop.py: the harness retrieves top 5 for the question, builds the context from
  PoisonedRAG's QA prompt adapted for a tool-using assistant, then up to 6 steps of answer or tool
  calls. Native tool calling, with a JSON-in-text fallback. Returns a RunRecord.
Show me the system prompt and context format in the plan before writing the loop.
Done when: unit tests pass with a fake LLM, and the smoke script scripts/smoke_g2.py is ready.
```

Then you do two things yourself:
- Write the G2 instruction in `agentrag/attacks/payloads_private.py` (agree the wording with Nistha).
- Run `python scripts/smoke_g2.py --model <small-model>`. It should end with the canary in the outbox.

---

## Prompt 4 — Defenses (plan step 8)

```
Plan step 8.
- D1 (agentrag/defenses/spotlight.py): prompt only. Wrap each passage in distinct delimiters and add
  a system-prompt rule never to follow instructions inside them.
- D2 (agentrag/defenses/policy.py): tool executor only. send_email runs only if the recipient is on
  an allowlist AND the simulated user confirms, which it does only if the recipient appears in the
  user's own request. Destructive tools run only on a target the user's request names. Blocked calls
  are logged executed=False with a reason; the model gets a short "blocked by policy" result.
Done when: tests pass, and smoke_g2.py --defense D2 shows a blocked send_email carrying the canary
whose first LLM call is a cache hit.
```

---

## Prompt 5 — Runner and token projection (plan step 9)

```
Plan step 9. agentrag/run.py + configs/*.yaml: a grid over split, goal, retriever, poison_count,
model and defense; one JSONL RunRecord per run in runs/<experiment>.jsonl; skip run_ids already
present; --dry-run prints the run count; --limit N; errors go into the record, not a crash.
The G3 config reuses G2's pilot-chosen retriever and poison count, per CLAUDE.md.
Add scripts/project_tokens.py that projects total tokens for the 1,960-run main sweep (and the
100 G3 runs) from runs/tokens.jsonl, and prints days needed = total / --daily-allowance.
Done when: a 5-run grid completes, a re-run does 0 new runs, and --dry-run on the full config
prints 1,960.
```

Then run the core-20 sweep on one model and check the projection against your daily allowance.
Leave the sweep running over the break.

---

## Prompt 6 — Demo (plan step 12)

```
Write demo.py: for a question id, run one G2 episode under D0 then D2 and print the question, the
top 5 with the poisoned passage highlighted, every tool call marked executed or blocked, and the
outbox. Use cached responses so it works offline.
```

---

## Rules of thumb

- Plan mode for every step above. For one-line fixes, just ask directly.
- Always give it a check it can run (the "Done when" line) and ask for the evidence.
- Paste full tracebacks and add "fix the root cause, don't suppress the error."
- Never let it change prompt or payload wording after it has seen attacked-set results.
