# Fin_Expenses — Financial Expense Analyzer

An AI-powered financial expense analysis pipeline that transforms raw transaction CSV files into executive-grade expense reports using a Medallion architecture (Bronze → Silver → Gold), driven by LLM agents with human-in-the-loop approval at every stage.

---

## What It Does

1. You upload a transactions CSV and type a business question (e.g. *"Which categories are over budget?"*)
2. AI agents profile your data and generate transformation rules (STTM) for each layer
3. You review and approve the rules at each stage
4. The pipeline produces a self-contained HTML report with Plotly charts answering your question

---

## Project Structure

```
Fin_Expenses/
├── agents/
│   ├── orchestrator.py       # Supervisor agent — coordinates all four phases
│   ├── profiler.py           # Profiles uploaded CSV files (stats, semantics)
│   ├── sttm_generator.py     # Generates Bronze / Silver / Gold transformation rules
│   ├── bronze_agent.py       # Ingests CSVs → Bronze Parquet (renames, type casts)
│   ├── silver_agent.py       # Cleanses Bronze → Silver Parquet (nulls, dedup, dates)
│   ├── gold_agent.py         # Materialises Silver → Gold Parquet (joins, aggregations)
│   └── reporter.py           # Runs DuckDB SQL → HTML report with Plotly charts
│
├── app/
│   └── streamlit_app.py      # Streamlit UI — the entry point users interact with
│
├── core/
│   ├── config.py             # All paths + LLM provider selection (Groq / Gemini)
│   ├── audit.py              # Dual-sink logger: per-run JSONL + rotating log file
│   ├── observability.py      # Agent trace logger (plan, tool calls, timing)
│   └── memory.py             # ChromaDB semantic store for past reports
│
├── data/
│   ├── landing/              # Uploaded CSVs saved here before processing
│   ├── bronze_layer/         # Bronze Parquet outputs
│   ├── silver_layer/         # Silver Parquet outputs
│   ├── gold_layer/           # Gold Parquet outputs
│   ├── sttm/                 # Generated STTM CSV files
│   ├── profiles/             # JSON data profiles
│   └── traces/               # Per-agent JSON reasoning traces
│
├── audit_logs/               # Per-run JSONL audit event files
├── logs/                     # Rotating application log (fin_expenses.log)
├── reports/                  # HTML + JSON report outputs
├── sample_data/
│   └── transactions.csv      # 50-row sample dataset to get started
├── .env                      # API keys (fill in before running)
└── requirements.txt          # Python dependencies
```

---

## Pipeline Architecture

```
Upload CSV(s) + Business Question
         │
         ▼
[Phase 1] Profile data → Generate Bronze STTM
         │
         ⏸ Human reviews & approves Bronze rules
         ▼
[Phase 2] Execute Bronze ingestion → Generate Silver STTM
         │
         ⏸ Human reviews & approves Silver rules
         ▼
[Phase 3] Execute Silver cleansing → Generate Gold STTM
         │
         ⏸ Human reviews & approves Gold rules
         ▼
[Phase 4] Execute Gold materialisation → Generate HTML Report
         │
         ▼
    📊 Expense Report with Plotly Charts
```

Each phase is driven by an autonomous LLM Supervisor agent that plans, dispatches specialist agents, and verifies outputs before proceeding.

---

## Setup & Installation

### 1. Prerequisites
- Python 3.10 or higher
- A free Groq API key from [console.groq.com](https://console.groq.com) *(or a Google Gemini key)*

### 2. Install dependencies

```bash
cd "Fin_Expenses"
pip install -r requirements.txt
```

### 3. Configure API key

Open `.env` and fill in your key:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_key_here
GOOGLE_API_KEY=
```

> Only one key is required. Groq is the default and recommended option (free tier is generous).

### 4. Run the app

```bash
streamlit run app/streamlit_app.py
```

The app opens at `http://localhost:8501` in your browser.

---

## Quick Start with Sample Data

1. Launch the app with `streamlit run app/streamlit_app.py`
2. Upload `sample_data/transactions.csv`
3. Enter a business question, for example:
   - *"Which expense categories are consuming the most budget?"*
   - *"What is my monthly spending trend across Jan–Apr 2025?"*
   - *"Which months had the highest total expenses?"*
4. Click **Start Analysis** and follow the three approval screens
5. Download your HTML expense report

---

## Sample Data (`sample_data/transactions.csv`)

| Column | Description | Example |
|---|---|---|
| `transaction_id` | Unique transaction ID | 1001 |
| `date` | Transaction date (YYYY-MM-DD) | 2025-01-06 |
| `description` | Human-readable label | House Rent Payment |
| `amount` | Transaction amount (INR) | 22000.00 |
| `category` | Expense category | Rent |
| `account` | Bank / card account | HDFC Savings |
| `type` | debit or credit | debit |

**50 rows covering Jan–Apr 2025 across 11 categories:**
Food & Groceries, Food & Dining, Rent, Utilities, Transport, Shopping, Health & Fitness, Healthcare, Entertainment, Education, Income

---

## Logging

Every pipeline run writes to two places:

| Log | Location | Format | Purpose |
|---|---|---|---|
| Audit trail | `audit_logs/{run_id}.jsonl` | JSONL | Per-run machine-readable event log; shown in the UI |
| Application log | `logs/fin_expenses.log` | Rotating text (10 MB × 5 backups) | Human-readable; tail this for live troubleshooting |
| Agent traces | `data/traces/trace_{agent}_{run_id}.json` | JSON | Full reasoning trace: plan, tool calls, timing |

---

## Tech Stack

| Component | Library |
|---|---|
| LLM Agent Framework | LangChain + LangGraph |
| LLM (default) | Groq — `llama-3.3-70b-versatile` |
| LLM (fallback) | Google Gemini — `gemini-2.5-flash` |
| Data Processing | Pandas + PyArrow |
| Analytics Engine | DuckDB (in-memory SQL) |
| Charts | Plotly |
| Vector Memory | ChromaDB (local) |
| UI | Streamlit |

---

## Troubleshooting

**App fails to start with import errors**
Run `pip install -r requirements.txt` again to ensure all packages are installed.

**Pipeline fails with LLM API error**
Check that your `GROQ_API_KEY` in `.env` is correct and not expired. Get a new key at [console.groq.com](https://console.groq.com).

**STTM file is empty (0 rows)**
This can happen if the LLM returned malformed JSON. Restart the pipeline — the agents retry automatically on the next run.

**Report not generated**
Check `logs/fin_expenses.log` for the error. The most common cause is an empty Gold layer (no rows passed the Silver cleansing rules). Ensure your STTM approval includes the `amount` and `category` columns.
