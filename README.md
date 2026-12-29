# Context-Aware Project Assistant (RAG + agent + human approval)

An assistant that answers questions about a project from its own documents,
cites the sources, says when the documents don't contain the answer, and asks
for human approval before recording any suggested action.

The project data is synthetic ("Retail AI-OS"), written to contain realistic
problems: an outdated budget, a rescheduled milestone, overdue tasks and
questions the documents cannot answer.

## How it works

```
question -> rewrite (only for follow-ups) -> retrieve (ChromaDB) -> answer + optional proposal
                                                                      |
                                           proposal validated in code -> human approval -> record to log
```

- **Ingestion:** Markdown files in `data/` are split by heading. Each chunk keeps
  its source file, section and date as metadata.
- **Retrieval:** Gemini embeddings stored in ChromaDB, searched by similarity.
- **Answering:** one structured model call returns the answer and, only for
  status, delay, risk or priority questions, one proposed action.
- **Checks in code, not just in the prompt:** a proposed task ID must appear in
  the retrieved text, or the proposal is dropped.
- **Approval:** LangGraph pauses the run with `interrupt()`. Only an explicit
  "yes" writes to `actions_log.jsonl`; anything else records nothing.
- **Memory:** the last three exchanges are kept per conversation, and a
  follow-up such as "who owns it?" is rewritten into a standalone question
  before searching.

## Design decisions

- **Split by heading, not by character count**, so each meeting or section stays
  whole and keeps its date.
- **Date metadata on every chunk**, and today's date in the prompt, so that
  conflicting sources are resolved in favour of the newest, and old records are
  flagged as possibly out of date.
- **The index is rebuilt from scratch** on each run. This avoids duplicated or
  stale chunks. Stable chunk IDs with updates would be the scalable version.
- **Gemini's temperature setting is ignored by this model**, so grounding comes
  from the prompt, retrieval and tests, not from sampling settings.

## Setup

Requires Python 3.12 (3.14 was avoided deliberately for package compatibility;
this setup has not been tested on a clean machine).

```
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file (never commit it):

```
GOOGLE_API_KEY=your_key_here
```

Optional: set `GEMINI_MODEL` to choose a model (default `gemini-3.8-flash`).

Build the index, then start the app:

```
python -m ingestion.build_index
streamlit run app.py
```

A terminal chat is also available with `python -m agent.graph`.

## Testing

- `python -m evaluation.offline_tests`: five logic tests using a fake model
  (approve records, reject doesn't, invented task IDs dropped, lookups propose
  nothing, follow-up memory). No API calls.
- `python -m evaluation.runner [case ids]`: seven end-to-end cases from
  `evaluation/cases.json` against the real model. The runner writes to a
  temporary log, so your real log is untouched.

Results so far (2026-12-29): 5/5 offline tests; 6 of 7 real-model cases passed
(`propose_reject` not yet run on the real model because of the daily quota).
The checks are keyword-based, so they are a rough filter, not a quality score.

## Known limitations

- Free-tier limits are tight (20 generate requests per day and 5 per minute for
  the model used, as reported by the API on 2026-12-29), which is why the runner
  paces itself and runs cases in groups.
- Answers vary between runs, and the model sometimes copies the chunk label
  format when citing.
- The sources recorded in the action log are the chunks retrieved, not only the
  ones that supported the action.
- Conversation state is held in memory only; restarting loses it.
- LangSmith tracing is not integrated yet.
- The data is synthetic and the document set is small enough to fit in a
  context window; retrieval is used to model the real-scale problem.

## Project layout

```
data/          project documents
ingestion/     loader, chunker, index builder
retrieval/     grounding prompt and context formatting
agent/         LangGraph workflow
evaluation/    test cases, runner, offline tests
app.py         Streamlit interface
```