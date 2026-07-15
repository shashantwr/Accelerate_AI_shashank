"""Workflow orchestrator for the Financial Expense Analyzer pipeline.

Four HITL-gated phases, each driven by an autonomous Supervisor ReAct agent:

  Phase 1 — Profile & Bronze STTM
  Phase 2 — Bronze Execution & Silver STTM
  Phase 3 — Silver Execution & Gold STTM
  Phase 4 — Gold Execution & Report

UI contract (called by streamlit_app.py):
    run_until_bronze_sttm(uploaded_files, business_intent) -> PipelineState
    run_bronze_to_silver_sttm(state) -> PipelineState
    run_silver_to_gold_sttm(state) -> PipelineState
    run_gold_and_report(state) -> PipelineState
"""

import json
import uuid
import traceback
from typing import TypedDict
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from core.audit import AuditLogger, get_logger
from core.config import LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL, GOOGLE_API_KEY, GEMINI_MODEL
from core.memory import store_document
from core.observability import AgentTrace
from agents.profiler import profile_multiple_datasets
from agents.sttm_generator import generate_bronze_sttm, generate_silver_sttm, generate_gold_sttm
from agents.bronze_agent import execute_bronze
from agents.silver_agent import execute_silver
from agents.gold_agent import execute_gold
from agents.reporter import generate_report

_logger = get_logger("fin_expenses.orchestrator")


class PipelineState(TypedDict):
    run_id: str
    status: str
    uploaded_files: list[str]
    business_intent: str
    profile_path: str
    sttm_bronze_path: str
    sttm_silver_path: str
    sttm_gold_path: str
    bronze_sttm_approved: bool
    silver_sttm_approved: bool
    gold_sttm_approved: bool
    bronze_output_paths: list[str]
    silver_output_paths: list[str]
    gold_output_paths: list[str]
    report_path: str
    error: str


SUPERVISOR_PROMPT = """You are the Pipeline Supervisor for a Financial Expense Analyzer pipeline.
You are a fully autonomous ReAct agent. You think about the pipeline state, plan which
specialist agents to call and in what order, dispatch them as tools, verify outputs,
and decide when the phase is complete.

## What this pipeline does
Transforms raw financial CSV files (transactions, expenses, budgets) through three layers:
  Bronze → raw ingestion with lineage metadata
  Silver → cleansed, typed, deduplicated financial data
  Gold   → analytics-ready aggregated expense tables (category totals, monthly trends)
Then produces a business-intent-driven financial report with expense charts.

## Operating mode — follow for every phase

1. THINK: Read the phase goal. What is the current pipeline state?
   What financial data is available? What needs to be produced by end of this phase?

2. PLAN: Write your explicit plan before calling any tool:
   - Which agents to call, in what order?
   - What goal to give each agent?
   - What output to expect, and how will you verify it?

3. ACT: Dispatch each specialist agent tool with a rich, specific goal description.
   Each tool launches a fully autonomous agent that inspects its own inputs,
   forms its own plan, executes, and verifies. Trust them.

4. VERIFY: After each tool returns, check:
   - Did it return the expected keys (profile_path, sttm_path, output_paths)?
   - Are paths non-empty? If a tool returns an error, stop immediately.

5. CONFIRM: Summarise what was accomplished once all phase tools complete.

## Tool contract
- Every tool captures its own file paths, run IDs, and context via closure.
- Pass a `goal` parameter describing what you need — NOT the implementation details.
- Tool outputs are JSON objects — read them to verify completion.
- Do NOT attempt to pass file paths between tools — each tool resolves its own inputs.

## Error handling
- If any tool raises an error or returns an error key, stop immediately.
- Report the error clearly including which tool failed.
- Do not attempt the next tool after a failure."""


def _make_llm():
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(api_key=GOOGLE_API_KEY, model=GEMINI_MODEL)


def _make_phase1_tools(uploaded_files: list[str], run_id: str):
    scratchpad: dict = {}

    @tool
    def profiler_agent_tool(goal: str) -> str:
        """Dispatch the autonomous Data Profiler agent.

        Profiles the uploaded financial CSV files: column stats, semantic meanings,
        potential join keys, data quality observations. Produces a combined JSON profile
        used by the STTM agent to generate Bronze transformation rules.
        Returns JSON: {"profile_path": "path/to/profile.json"}.
        Call this BEFORE sttm_agent_tool.
        """
        _logger.info(f"[{run_id[:8]}] Dispatching profiler | goal: {goal[:80]}")
        profile_path = profile_multiple_datasets(
            file_paths=uploaded_files,
            run_id=run_id,
            task_description=(
                f"{goal}\n\nRun ID: {run_id}\nFiles: {uploaded_files}\n"
                "Inspect files first, compute full statistics, return semantic analysis "
                "covering all columns, join keys, and quality notes."
            ),
        )
        scratchpad["profile_path"] = profile_path
        return json.dumps({"profile_path": profile_path})

    @tool
    def sttm_agent_tool(goal: str) -> str:
        """Dispatch the autonomous STTM generation agent (Bronze layer).

        Generates Bronze ingestion rules from the data profile: column renames,
        type casts (amounts as float, dates as date), metadata rows.
        Requires profiler_agent_tool to have run first.
        Returns JSON: {"sttm_path": "path/to/sttm.csv", "row_count": N}.
        """
        if "profile_path" not in scratchpad:
            return json.dumps({"error": "profiler_agent_tool must run before sttm_agent_tool"})
        _logger.info(f"[{run_id[:8]}] Dispatching STTM agent (Bronze) | goal: {goal[:80]}")
        sttm_path = generate_bronze_sttm(
            profile_path=scratchpad["profile_path"],
            run_id=run_id,
            task_description=(
                f"{goal}\n\nRun ID: {run_id}\nLayer: Bronze\nProfile: {scratchpad['profile_path']}\n"
                "Bronze is intent-agnostic. Map every financial column mechanically. "
                "Add _load_timestamp and _source_file rows. No surrogate key."
            ),
        )
        scratchpad["sttm_bronze_path"] = sttm_path
        return json.dumps({"sttm_path": sttm_path})

    return profiler_agent_tool, sttm_agent_tool, scratchpad


def _make_phase2_tools(uploaded_files: list[str], sttm_bronze_path: str, run_id: str):
    scratchpad: dict = {}

    @tool
    def bronze_agent_tool(goal: str) -> str:
        """Dispatch the autonomous Bronze layer ingestion agent.

        Ingests raw financial CSV files using the approved STTM rules: column renames,
        type casts (amounts to float, dates to date), metadata injection.
        Returns JSON: {"bronze_output_paths": ["path1.parquet", ...]}.
        Call BEFORE sttm_agent_tool.
        """
        _logger.info(f"[{run_id[:8]}] Dispatching Bronze agent | goal: {goal[:80]}")
        output_paths = execute_bronze(
            input_files=uploaded_files,
            sttm_path=sttm_bronze_path,
            run_id=run_id,
            task_description=(
                f"{goal}\n\nRun ID: {run_id}\nInput CSV files: {uploaded_files}\n"
                f"Approved Bronze STTM: {sttm_bronze_path}\n"
                "Inspect files and STTM rules first. Plan transformations per file. Then execute."
            ),
        )
        scratchpad["bronze_output_paths"] = output_paths
        return json.dumps({"bronze_output_paths": output_paths})

    @tool
    def sttm_agent_tool(goal: str) -> str:
        """Dispatch the autonomous STTM generation agent (Silver layer).

        Generates Silver cleansing rules from Bronze Parquet outputs: null handling
        (fill amount nulls with 0, drop date nulls), deduplication, date standardisation
        to YYYY-MM-DD, category title-casing, surrogate key injection.
        Requires bronze_agent_tool to have run first.
        Returns JSON: {"sttm_path": "path/to/sttm.csv", "row_count": N}.
        """
        if "bronze_output_paths" not in scratchpad:
            return json.dumps({"error": "bronze_agent_tool must run before sttm_agent_tool"})
        _logger.info(f"[{run_id[:8]}] Dispatching STTM agent (Silver) | goal: {goal[:80]}")
        sttm_path = generate_silver_sttm(
            bronze_output_paths=scratchpad["bronze_output_paths"],
            bronze_sttm_path=sttm_bronze_path,
            run_id=run_id,
            task_description=(
                f"{goal}\n\nRun ID: {run_id}\nLayer: Silver\n"
                f"Bronze outputs: {scratchpad['bronze_output_paths']}\n"
                "Silver is intent-agnostic. Apply financial cleansing: "
                "standardise dates, cast amounts to float, title-case categories, "
                "dedup, add surrogate key as first row."
            ),
        )
        scratchpad["sttm_silver_path"] = sttm_path
        return json.dumps({"sttm_path": sttm_path})

    return bronze_agent_tool, sttm_agent_tool, scratchpad


def _make_phase3_tools(bronze_output_paths: list[str], sttm_silver_path: str,
                       business_intent: str, run_id: str):
    scratchpad: dict = {}

    @tool
    def silver_agent_tool(goal: str) -> str:
        """Dispatch the autonomous Silver layer cleansing agent.

        Cleanses Bronze financial Parquets using approved STTM rules: null handling,
        deduplication, date standardisation, amount casting, category normalisation.
        Returns JSON: {"silver_output_paths": ["path1.parquet", ...]}.
        Call BEFORE sttm_agent_tool.
        """
        _logger.info(f"[{run_id[:8]}] Dispatching Silver agent | goal: {goal[:80]}")
        output_paths = execute_silver(
            input_files=bronze_output_paths,
            sttm_path=sttm_silver_path,
            run_id=run_id,
            task_description=(
                f"{goal}\n\nRun ID: {run_id}\nBronze inputs: {bronze_output_paths}\n"
                f"Approved Silver STTM: {sttm_silver_path}\n"
                "Inspect Bronze schemas and STTM rules first. Plan cleansing per column. Execute."
            ),
        )
        scratchpad["silver_output_paths"] = output_paths
        return json.dumps({"silver_output_paths": output_paths})

    @tool
    def sttm_agent_tool(goal: str) -> str:
        """Dispatch the autonomous STTM generation agent (Gold layer).

        Generates Gold materialisation rules from Silver Parquet outputs, shaped to
        answer the business question: category-level expense aggregations, monthly
        trend tables, budget vs actual comparisons. Intent-driven.
        Requires silver_agent_tool to have run first.
        Returns JSON: {"sttm_path": "path/to/sttm.csv", "row_count": N}.
        """
        if "silver_output_paths" not in scratchpad:
            return json.dumps({"error": "silver_agent_tool must run before sttm_agent_tool"})
        _logger.info(f"[{run_id[:8]}] Dispatching STTM agent (Gold) | goal: {goal[:80]}")
        sttm_path = generate_gold_sttm(
            silver_output_paths=scratchpad["silver_output_paths"],
            silver_sttm_path=sttm_silver_path,
            business_intent=business_intent,
            run_id=run_id,
            task_description=(
                f"{goal}\n\nRun ID: {run_id}\nLayer: Gold\n"
                f"Business intent: {business_intent}\n"
                f"Silver outputs: {scratchpad['silver_output_paths']}\n"
                "Inspect Silver schemas first. Plan joins, aggregations, and table structure "
                "to best serve the business question. Add surrogate key as first row."
            ),
        )
        scratchpad["sttm_gold_path"] = sttm_path
        return json.dumps({"sttm_path": sttm_path})

    return silver_agent_tool, sttm_agent_tool, scratchpad


def _make_phase4_tools(silver_output_paths: list[str], sttm_gold_path: str,
                       business_intent: str, run_id: str):
    scratchpad: dict = {}

    @tool
    def gold_agent_tool(goal: str) -> str:
        """Dispatch the autonomous Gold layer materialisation agent.

        Materialises analytics-ready Gold Parquet tables from Silver inputs using
        approved STTM rules: joins, renames, aggregations, surrogate key injection.
        Returns JSON: {"gold_output_paths": ["path1.parquet", ...]}.
        Call BEFORE reporter_agent_tool.
        """
        _logger.info(f"[{run_id[:8]}] Dispatching Gold agent | goal: {goal[:80]}")
        output_paths = execute_gold(
            input_files=silver_output_paths,
            sttm_path=sttm_gold_path,
            run_id=run_id,
            task_description=(
                f"{goal}\n\nRun ID: {run_id}\nSilver inputs: {silver_output_paths}\n"
                f"Approved Gold STTM: {sttm_gold_path}\n"
                "Inspect Silver schemas and Gold STTM rules first. Plan joins and aggregations. Execute."
            ),
        )
        scratchpad["gold_output_paths"] = output_paths
        return json.dumps({"gold_output_paths": output_paths})

    @tool
    def reporter_agent_tool(goal: str) -> str:
        """Dispatch the autonomous Financial Reporter agent.

        Inspects Gold expense tables, writes DuckDB SQL to answer the business question,
        and renders a self-contained HTML report with Plotly expense charts.
        Requires gold_agent_tool to have run first.
        Returns JSON: {"report_path": "path/to/report.html"}.
        """
        if "gold_output_paths" not in scratchpad:
            return json.dumps({"error": "gold_agent_tool must run before reporter_agent_tool"})
        _logger.info(f"[{run_id[:8]}] Dispatching Reporter agent | goal: {goal[:80]}")
        report_path = generate_report(
            gold_files=scratchpad["gold_output_paths"],
            business_intent=business_intent,
            run_id=run_id,
            task_description=(
                f"{goal}\n\nRun ID: {run_id}\nBusiness question: {business_intent}\n"
                f"Gold files: {scratchpad['gold_output_paths']}\n"
                "Inspect Gold tables first. Plan SQL to directly answer the business question. "
                "Load tables, execute query, analyse results, produce HTML report with charts."
            ),
        )
        scratchpad["report_path"] = report_path
        return json.dumps({"report_path": report_path})

    return gold_agent_tool, reporter_agent_tool, scratchpad


def _run_supervisor(tools: list, phase_goal: str, phase_name: str, run_id: str) -> dict:
    trace = AgentTrace(f"supervisor_{phase_name}", run_id)
    trace.set_input(phase=phase_name, goal=phase_goal,
                    tools_available=[t.name for t in tools])

    llm = _make_llm()
    agent = create_agent(llm, tools, system_prompt=SUPERVISOR_PROMPT)

    _logger.info(f"[{run_id[:8]}] Supervisor starting {phase_name}")

    try:
        result = agent.invoke({"messages": [HumanMessage(content=phase_goal)]})
    except Exception as e:
        trace.fail(str(e))
        raise

    messages = result.get("messages", [])
    trace.extract_from_messages(messages)

    final_summary = ""
    for msg in reversed(messages):
        content = getattr(msg, "content", "")
        if type(msg).__name__ == "AIMessage" and isinstance(content, str) and content.strip():
            final_summary = content.strip()[:400]
            break

    trace.set_output(phase=phase_name, summary=final_summary).complete()
    _logger.info(f"[{run_id[:8]}] Supervisor completed {phase_name}")
    return result


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def run_until_bronze_sttm(uploaded_files: list[str], business_intent: str) -> PipelineState:
    """Phase 1: Profile data and generate Bronze STTM. Pauses for HITL approval."""
    run_id = str(uuid.uuid4())
    audit = AuditLogger(run_id)
    _logger.info(f"[{run_id[:8]}] Pipeline started | intent: {business_intent[:80]}")
    audit.log("orchestrator", "pipeline_started",
              intent=business_intent, status="started", phase="upload",
              rationale="User submitted files and intent. Profiling and Bronze STTM generation begins.")
    store_document(
        doc_id=f"intent_{run_id}",
        text=business_intent,
        metadata={"type": "business_intent", "run_id": run_id},
    )

    state: PipelineState = {
        "run_id": run_id, "status": "profiling",
        "uploaded_files": uploaded_files, "business_intent": business_intent,
        "profile_path": "", "sttm_bronze_path": "", "sttm_silver_path": "", "sttm_gold_path": "",
        "bronze_sttm_approved": False, "silver_sttm_approved": False, "gold_sttm_approved": False,
        "bronze_output_paths": [], "silver_output_paths": [], "gold_output_paths": [],
        "report_path": "", "error": "",
    }

    profiler_t, sttm_t, scratchpad = _make_phase1_tools(uploaded_files, run_id)

    try:
        audit.log("orchestrator", "phase1_supervisor_started",
                  status="in_progress", phase="phase1",
                  rationale="Supervisor will autonomously profile data and generate Bronze STTM.")
        _run_supervisor(
            tools=[profiler_t, sttm_t],
            phase_goal=(
                f"Phase 1 for run_id='{run_id}'.\nUploaded files: {uploaded_files}\n\n"
                "Accomplish two things:\n"
                "1. Profile the uploaded financial CSV files — column semantics, data quality, join keys.\n"
                "2. Use the profile to generate a complete Bronze STTM covering every column with "
                "ingestion rules (type casts for amounts/dates, metadata rows).\n"
                "Bronze is intent-agnostic. Plan tools to call and their order. Verify each output."
            ),
            phase_name="phase1", run_id=run_id,
        )
        state.update({
            "profile_path": scratchpad.get("profile_path", ""),
            "sttm_bronze_path": scratchpad.get("sttm_bronze_path", ""),
            "status": "awaiting_bronze_sttm_approval",
        })
        audit.log("orchestrator", "phase1_supervisor_completed",
                  status="success", phase="phase1",
                  profile_path=scratchpad.get("profile_path"),
                  sttm_bronze_path=scratchpad.get("sttm_bronze_path"))
    except Exception as e:
        state.update({"error": f"Phase 1 failed: {e}\n{traceback.format_exc()}", "status": "failed"})
        audit.log("orchestrator", "phase1_supervisor_failed",
                  status="failed", phase="phase1", detail=str(e))
        _logger.error(f"[{run_id[:8]}] Phase 1 failed: {e}")

    return state


def run_bronze_to_silver_sttm(state: PipelineState) -> PipelineState:
    """Phase 2: Execute Bronze layer and generate Silver STTM. Pauses for HITL approval."""
    audit = AuditLogger(state["run_id"])
    state["bronze_sttm_approved"] = True
    state["error"] = ""

    bronze_t, sttm_t, scratchpad = _make_phase2_tools(
        uploaded_files=state["uploaded_files"],
        sttm_bronze_path=state["sttm_bronze_path"],
        run_id=state["run_id"],
    )

    try:
        audit.log("orchestrator", "phase2_supervisor_started",
                  status="in_progress", phase="phase2",
                  rationale="Bronze STTM approved. Executing Bronze ingestion and generating Silver cleansing rules.")
        _run_supervisor(
            tools=[bronze_t, sttm_t],
            phase_goal=(
                f"Phase 2 for run_id='{state['run_id']}'.\n"
                f"Raw CSV files: {state['uploaded_files']}\n"
                f"Approved Bronze STTM: {state['sttm_bronze_path']}\n\n"
                "Accomplish two things:\n"
                "1. Execute Bronze ingestion: apply approved STTM rules to transform raw CSVs "
                "into Bronze Parquet files with financial column types and lineage metadata.\n"
                "2. Inspect Bronze outputs and generate a Silver STTM: null handling "
                "(amounts→fill 0, dates→drop null), dedup, date standardisation YYYY-MM-DD, "
                "category title-casing, surrogate key as first row.\n"
                "Plan tools in order. Verify each output before proceeding."
            ),
            phase_name="phase2", run_id=state["run_id"],
        )
        state.update({
            "bronze_output_paths": scratchpad.get("bronze_output_paths", []),
            "sttm_silver_path": scratchpad.get("sttm_silver_path", ""),
            "status": "awaiting_silver_sttm_approval",
        })
        audit.log("orchestrator", "phase2_supervisor_completed",
                  status="success", phase="phase2",
                  bronze_output_paths=scratchpad.get("bronze_output_paths"),
                  sttm_silver_path=scratchpad.get("sttm_silver_path"))
    except Exception as e:
        state.update({"error": f"Phase 2 failed: {e}\n{traceback.format_exc()}", "status": "failed"})
        audit.log("orchestrator", "phase2_supervisor_failed",
                  status="failed", phase="phase2", detail=str(e))
        _logger.error(f"[{state['run_id'][:8]}] Phase 2 failed: {e}")

    return state


def run_silver_to_gold_sttm(state: PipelineState) -> PipelineState:
    """Phase 3: Execute Silver layer and generate Gold STTM. Pauses for HITL approval."""
    audit = AuditLogger(state["run_id"])
    state["silver_sttm_approved"] = True
    state["error"] = ""

    silver_t, sttm_t, scratchpad = _make_phase3_tools(
        bronze_output_paths=state["bronze_output_paths"],
        sttm_silver_path=state["sttm_silver_path"],
        business_intent=state["business_intent"],
        run_id=state["run_id"],
    )

    try:
        audit.log("orchestrator", "phase3_supervisor_started",
                  status="in_progress", phase="phase3",
                  rationale="Silver STTM approved. Executing Silver cleansing and generating Gold materialisation rules.")
        _run_supervisor(
            tools=[silver_t, sttm_t],
            phase_goal=(
                f"Phase 3 for run_id='{state['run_id']}'.\n"
                f"Business intent: {state['business_intent']}\n"
                f"Bronze Parquet files: {state['bronze_output_paths']}\n"
                f"Approved Silver STTM: {state['sttm_silver_path']}\n\n"
                "Accomplish two things:\n"
                "1. Execute Silver cleansing: apply approved rules to Bronze Parquets producing "
                "cleansed Silver Parquets with surrogate keys.\n"
                "2. Generate a Gold STTM aligned to the business intent: define joins, "
                "amount aggregations (SUM by category/month), and table structure for "
                "the Reporter to answer the expense question.\n"
                "Plan tools in order. Verify each output before proceeding."
            ),
            phase_name="phase3", run_id=state["run_id"],
        )
        state.update({
            "silver_output_paths": scratchpad.get("silver_output_paths", []),
            "sttm_gold_path": scratchpad.get("sttm_gold_path", ""),
            "status": "awaiting_gold_sttm_approval",
        })
        audit.log("orchestrator", "phase3_supervisor_completed",
                  status="success", phase="phase3",
                  silver_output_paths=scratchpad.get("silver_output_paths"),
                  sttm_gold_path=scratchpad.get("sttm_gold_path"))
    except Exception as e:
        state.update({"error": f"Phase 3 failed: {e}\n{traceback.format_exc()}", "status": "failed"})
        audit.log("orchestrator", "phase3_supervisor_failed",
                  status="failed", phase="phase3", detail=str(e))
        _logger.error(f"[{state['run_id'][:8]}] Phase 3 failed: {e}")

    return state


def run_gold_and_report(state: PipelineState) -> PipelineState:
    """Phase 4: Execute Gold layer and generate the financial report."""
    audit = AuditLogger(state["run_id"])
    state["gold_sttm_approved"] = True
    state["error"] = ""

    gold_t, reporter_t, scratchpad = _make_phase4_tools(
        silver_output_paths=state["silver_output_paths"],
        sttm_gold_path=state["sttm_gold_path"],
        business_intent=state["business_intent"],
        run_id=state["run_id"],
    )

    try:
        audit.log("orchestrator", "phase4_supervisor_started",
                  status="in_progress", phase="phase4",
                  rationale="Gold STTM approved. Executing Gold materialisation and generating financial report.")
        _run_supervisor(
            tools=[gold_t, reporter_t],
            phase_goal=(
                f"Phase 4 for run_id='{state['run_id']}'.\n"
                f"Business intent: {state['business_intent']}\n"
                f"Silver Parquet files: {state['silver_output_paths']}\n"
                f"Approved Gold STTM: {state['sttm_gold_path']}\n\n"
                "Accomplish two things:\n"
                "1. Execute Gold materialisation: apply approved rules to produce analytics-ready "
                "Gold Parquets (expense summaries, monthly trends).\n"
                "2. Dispatch the Reporter to inspect Gold tables, write SQL to answer the "
                "business question, and produce an HTML financial report with expense charts.\n"
                "Verify Gold tables are populated before dispatching Reporter. "
                "Plan tools in order. Verify each output."
            ),
            phase_name="phase4", run_id=state["run_id"],
        )
        state.update({
            "gold_output_paths": scratchpad.get("gold_output_paths", []),
            "report_path": scratchpad.get("report_path", ""),
            "status": "completed",
        })
        audit.log("orchestrator", "phase4_supervisor_completed",
                  status="success", phase="phase4",
                  gold_output_paths=scratchpad.get("gold_output_paths"),
                  report_path=scratchpad.get("report_path"))
        _logger.info(f"[{state['run_id'][:8]}] Pipeline completed → {scratchpad.get('report_path')}")
    except Exception as e:
        state.update({"error": f"Phase 4 failed: {e}\n{traceback.format_exc()}", "status": "failed"})
        audit.log("orchestrator", "phase4_supervisor_failed",
                  status="failed", phase="phase4", detail=str(e))
        _logger.error(f"[{state['run_id'][:8]}] Phase 4 failed: {e}")

    return state
