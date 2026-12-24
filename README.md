# Loan Underwriting AI

An end-to-end loan underwriting pipeline: **Upload → Extract → Verify → Underwrite → Compliance check → Human approval**.

Design rule: **the LLM reads and explains documents; plain code makes the decision.**

> Status: **Part 5 of 6 - synthetic data, policy engine, extraction, sequential Strands agents, PostgreSQL persistence, human review API and React traceability UI.** Full evaluation remains.

## Quick start

```bash
pip install -r requirements.txt
python -m datagen --count 40 --seed 42 --out data/synthetic   # generate + self-verify
python -m pytest -q                                           # 100+ tests, no network needed

# run the pipeline on one case / all cases
python -m loanuw run data/synthetic/cases/APP-0005 --backend fake --truth data/synthetic/ground_truth
python -m loanuw run data/synthetic/cases/APP-0005 --backend fake --truth data/synthetic/ground_truth --orchestration strands
export ANTHROPIC_API_KEY=...                                  # or --backend openai --model <name> (needs OPENAI_API_KEY)
                                                              # or --backend bedrock --model <id> (needs AWS creds)
python -m loanuw run-all data/synthetic/cases --backend anthropic \
       --truth data/synthetic/ground_truth --out runs/first
```

`--backend fake` replays the ground-truth answers instead of calling an extraction model. It proves the plumbing
(PDF text, prompt, JSON parsing, validation, policy) with no extraction API key. It does **not** measure model accuracy.
The optional `--orchestration strands` mode additionally runs four sequential Strands agents on Bedrock; it needs
AWS credentials and Bedrock model access (or pass `--model <bedrock-model-id>`). Agent summaries are included in
the result JSON under `agent_trace`. `--orchestration direct` remains the default and needs no Strands model calls.

## Persistence and human review

Install the added dependencies with `pip install -r requirements.txt`, then point `DATABASE_URL` at a PostgreSQL
database (or pass `--database-url`). Example for a local PostgreSQL instance:

```powershell
$env:DATABASE_URL = "postgresql+psycopg://loanuser:your-password@localhost:5432/loans"
python -m loanuw run data/synthetic/cases/APP-0001 --backend fake `
  --truth data/synthetic/ground_truth --database-url $env:DATABASE_URL
```

Processing stores the application, original PDF bytes and SHA-256 hashes, extracted fields and stats, deterministic
recommendation, agent summaries, and an audit event. The case status is `PENDING_REVIEW` regardless of its policy
recommendation. No policy recommendation is a final human decision.

Start the review API in another terminal with the same `DATABASE_URL`:

```powershell
$env:DATABASE_URL = "postgresql+psycopg://loanuser:your-password@localhost:5432/loans"
$env:LOANUW_REVIEW_API_KEY = "replace-with-a-long-random-local-secret"
python -m uvicorn loanuw.api:app --reload
```

The key is required on case-reading and review requests in the `X-Review-Key` header. Open
`http://127.0.0.1:8000/docs` to inspect the API. `GET /cases?status=PENDING_REVIEW` lists the review queue;
`GET /cases/{application_id}` returns the facts, document metadata/extractions, agent outputs and audit history.
Submit a human decision with a required reason and reviewer identity:

```json
POST /cases/APP-0001/review
{
  "decision": "APPROVE",
  "reason": "Reviewed the income and identity documents; evidence is consistent.",
  "reviewer": "reviewer@example.test"
}
```

The API then sets status to `APPROVED` or `REJECTED`, stores the final decision and reason, and appends an audit
event. Re-reviewing a finalized case returns a conflict instead of overwriting the record.

## React review UI

With PostgreSQL and the review API running, open a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`, enter the same `LOANUW_REVIEW_API_KEY`, and select a case. Each extracted leaf value
is shown with its PDF filename, page, and matching source line. Source matching is exact text/number matching over
the stored PDF text layer; values without a match are marked clearly. The UI can submit a reasoned human approval or
rejection. PDF coordinate highlights and chat are not implemented yet.

## What exists so far

| Path | Purpose |
|---|---|
| `loanuw/schemas.py` | Pydantic contracts for the application and each document type. Reused later to validate LLM extraction output. |
| `loanuw/extract.py`, `prompts.py`, `llm.py` | PDF text (`pdfplumber`) -> prompt -> Claude -> JSON -> Pydantic validation, with retry on invalid output. Backends: Anthropic API, OpenAI API, Bedrock, fake. |
| `loanuw/pipeline.py`, `cli.py` | `process_case` runs PDFs -> facts -> `policy.decide`; `python -m loanuw run / run-all`. |
| `loanuw/agents.py` | Optional four-agent Strands workflow: intake -> verification -> underwriting -> compliance. The underwriting tool calls the same deterministic policy engine; agents cannot override its outcome. |
| `loanuw/storage.py`, `api.py` | PostgreSQL records for cases, PDF bytes, extracted fields, agent outputs and audit events; REST endpoints for case review. |
| `loanuw/provenance.py`, `frontend/` | Page and source-line matching for extracted values and a React review queue with human decision controls. |
| `loanuw/policy.py` | Deterministic checks, underwriting maths (APR tiers, amortised payment, DTI) and the APPROVE / MANUAL_REVIEW / REJECT rules. |
| `datagen/` | Generator for fictional applicants and their PDFs (ID, payslip, bank statement, credit report). |
| `data/synthetic/` | 40 generated cases (seed 42). |
| `tests/` | Policy unit tests and dataset consistency tests. |

## How extraction works

1. `pdfplumber` reads each PDF's text layer (with `--- PAGE n ---` markers).
2. One Claude call per document, `temperature=0`, with the Pydantic JSON schema in the prompt.
3. The prompt says **transcribe, never correct**: the checks need the original (possibly tampered) numbers.
4. The reply must parse as JSON *and* validate against the schema. If not, the validator's error is sent back
   (up to 3 attempts). Still invalid -> the document is `UNREADABLE_DOCUMENT` and the case goes to manual review.
5. A PDF with no text layer fails fast (OCR is not implemented yet).
6. Token counts and seconds are recorded per document, for the cost/time numbers in the final evaluation.

Safety properties: the LLM never sees the policy or makes a decision; text inside `<document>` tags is declared to be
data, not instructions; a model failure can only push a case to human review, never to approval.

## Dataset layout

```
data/synthetic/
  cases/APP-0001/application.json      <- pipeline input: what the applicant typed
                 id_card.pdf  payslip.pdf  bank_statement.pdf  credit_report.pdf
  ground_truth/APP-0001.json           <- evaluation only: true fields, flags, decision, metrics
  manifest.csv                         <- one-line summary per case
```

Labels live in a separate folder so the pipeline can never read them by accident.

## Scenarios (40 cases)

| Scenario | Cases | Expected | What is wrong |
|---|---|---|---|
| clean_approve | 10 | APPROVE | nothing |
| clean_reject_dti | 3 | REJECT | DTI above 43% |
| clean_reject_credit | 3 | REJECT | credit score below 580 |
| clean_reject_income | 2 | REJECT | gross monthly income below $2,500 |
| borderline_dti | 3 | MANUAL_REVIEW | DTI 36-43% |
| borderline_credit | 2 | MANUAL_REVIEW | credit score 580-639 |
| fraud_salary_mismatch | 3 | REJECT | payslip pay inflated 25-60% vs. bank payroll deposits |
| fraud_name_mismatch | 3 | REJECT | one document belongs to someone else |
| fraud_balance_tamper | 3 | REJECT | bank balance edited; arithmetic does not reconcile |
| soft_id_expired | 2 | MANUAL_REVIEW | ID expired before application date |
| soft_address_mismatch | 2 | MANUAL_REVIEW | ID address differs from application |
| soft_stated_income | 2 | MANUAL_REVIEW | form income 22-50% above payslip |
| missing_document | 2 | MANUAL_REVIEW | one required document not uploaded |

## How the labels are made (and why they can be trusted)

1. Each case starts as a fully consistent application, tuned to a target risk profile.
2. A scenario applies at most one deliberate defect.
3. The finished case is run through `loanuw.policy.decide`. It must produce **exactly** the decision and flags the scenario intends, otherwise it is re-sampled.
4. `verify_dataset` re-checks every case: labels vs. policy, files vs. missing documents, and that every printed value is really in the PDF text layer.

## Hard negatives (things that look different but are fine)

The same person is printed as `Maria G. Alvarez`, `ALVAREZ, MARIA G`, `MARIA ALVAREZ`; addresses appear as `Street` / `St` and in upper case; dates use three formats; payslips use two templates with different labels ("Gross Pay" vs "Total Earnings", "Net Pay" vs "Take-Home Pay"). None of these should raise a flag, so they measure false positives in the fraud checks.

## Known limits (planned improvements)

- Document type comes from the file name (`payslip.pdf`); there is no classifier yet.
- No OCR: scanned PDFs are reported as unreadable.
- PDFs have a clean text layer. Scanned / photographed / noisy variants for OCR testing are not generated yet.
- Money is `float` rounded to cents with a tolerance; production code would use `Decimal`.
- DTI uses credit-report debts only (rent is shown on the bank statement but not counted).
- One payslip, monthly pay frequency, one bank account, US-style documents.
- All people, employers, banks and lenders are fictional. Every PDF is footed "SYNTHETIC DOCUMENT".

## Roadmap

1. ~~Synthetic data~~
2. ~~Core pipeline: `pdfplumber` + LLM JSON extraction → Pydantic validation → `policy.decide` from the command line~~ (live-model accuracy not measured yet)
3. ~~Strands agents: intake, verification, underwriting, compliance (calculations stay as tools)~~ (optional Bedrock orchestration added; deterministic CLI remains the default)
4. ~~PostgreSQL persistence, audit log, human approval step~~ (PostgreSQL records and review API added; production migrations/authentication remain)
5. ~~React UI with value-to-source traceability~~ (page and snippet evidence UI added; coordinate highlights/chat remain)
6. Evaluation: field accuracy, fraud precision/recall, decision match rate, cost and time per case
