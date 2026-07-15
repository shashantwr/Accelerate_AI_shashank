"""STTM generation agent — unified autonomous ReAct version for Financial Expenses.

Generates Source-to-Target Mappings for Bronze, Silver, and Gold layers,
with inner LLM prompts tuned for financial/expense data domains.

I/O contract:
    generate_bronze_sttm(profile_path, run_id, task_description) -> str
    generate_silver_sttm(bronze_output_paths, bronze_sttm_path, run_id, task_description) -> str
    generate_gold_sttm(silver_output_paths, silver_sttm_path, business_intent, run_id, task_description) -> str
"""

import json
import os
import pandas as pd
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from core.config import STTM_DIR, LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL, GOOGLE_API_KEY, GEMINI_MODEL
from core.audit import AuditLogger
from core.observability import AgentTrace
from core.audit import get_logger

_logger = get_logger("fin_expenses.sttm")


STTM_AGENT_PROMPT = """You are an autonomous Data Engineering Architect for a Financial Expense pipeline.
You generate Source-to-Target Mappings (STTM) for Bronze, Silver, and Gold layers.

## Operating sequence (follow EXACTLY)

1. THINK: Which STTM layer is requested — Bronze, Silver, or Gold?
2. INSPECT: Call inspect_context_tool FIRST to preview source data.
3. PLAN: How many STTM rows? What transformation patterns (rename, cast, null-handle, aggregate)?
4. ACT: Call EXACTLY ONE generation tool matching the requested layer.
5. VERIFY: Confirm STTM CSV was saved. Report path and row count.

## STTM rules by layer

### Bronze
- Direct pass-through or Indirect for renamed/type-cast columns.
- Cover EVERY source column — do not omit any.
- Add metadata rows: _load_timestamp and _source_file.
- No surrogate key in Bronze.

### Silver
- FIRST row: surrogate key (source_column='', target_column='pk_<stem>_silver_id',
  type='Indirect', logic='Auto-generated sequential surrogate primary key starting from 1').
- Apply null handling, deduplication, type casting (amounts as float, dates as YYYY-MM-DD).
- For id columns: type casting only.

### Gold
- FIRST row: surrogate key (source_column='', target_column='pk_gold_id',
  type='Indirect', logic='Auto-generated sequential surrogate primary key starting from 1').
- Join tables on matching key columns.
- Include aggregations (sum amounts by category, count transactions, monthly groupings).
- Shape tables to answer the business intent.

## Row schema (all layers)
source_schema, source_table, source_column, target_schema, target_table,
target_column, transformation_type, transformation_logic"""


def _prepare_bronze_context(profile_path: str) -> dict:
    with open(profile_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _prepare_silver_context(bronze_output_paths: list[str], bronze_sttm_path: str) -> list[dict]:
    try:
        sttm_df = pd.read_csv(bronze_sttm_path)
    except Exception as e:
        raise ValueError(f"Failed to read Bronze STTM '{bronze_sttm_path}': {e}")
    if "target_column" not in sttm_df.columns:
        raise ValueError(
            f"Bronze STTM missing 'target_column'. Found: {list(sttm_df.columns)}"
        )
    approved_cols = set(sttm_df.fillna("")["target_column"].unique())
    result = []
    for bp in bronze_output_paths:
        df = pd.read_parquet(bp)
        kept = [c for c in df.columns if c in approved_cols or c.startswith("_")]
        df = df[kept] if kept else df.iloc[:, :0]
        result.append({
            "filename": os.path.basename(bp),
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "sample": df.head(5).to_dict(orient="records"),
        })
    return result


def _prepare_gold_context(silver_output_paths: list[str], silver_sttm_path: str) -> list[dict]:
    try:
        sttm_df = pd.read_csv(silver_sttm_path)
    except Exception as e:
        raise ValueError(f"Failed to read Silver STTM '{silver_sttm_path}': {e}")
    if "target_column" not in sttm_df.columns:
        raise ValueError(
            f"Silver STTM missing 'target_column'. Found: {list(sttm_df.columns)}"
        )
    approved_cols = set(sttm_df.fillna("")["target_column"].unique())
    result = []
    for sp in silver_output_paths:
        df = pd.read_parquet(sp)
        kept = [c for c in df.columns if c in approved_cols or c.startswith("_")]
        df = df[kept] if kept else df.iloc[:, :0]
        result.append({
            "filename": os.path.basename(sp),
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "sample": df.head(5).to_dict(orient="records"),
        })
    return result


def _make_llm():
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(api_key=GOOGLE_API_KEY, model=GEMINI_MODEL)


def _parse_json_array(raw: str) -> list:
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0]
    elif "```" in raw:
        raw = raw.split("```")[1].split("```")[0]
    raw = raw.strip()
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        return json.loads(raw[start: end + 1])
    except (json.JSONDecodeError, ValueError):
        return []


def _make_sttm_tools(
    profile_path: str | None,
    bronze_output_paths: list[str] | None,
    bronze_sttm_path: str | None,
    silver_output_paths: list[str] | None,
    silver_sttm_path: str | None,
    business_intent: str | None,
    run_id: str,
    scratchpad: dict,
):
    @tool
    def inspect_context_tool(confirmation: str = "execute") -> str:
        """Preview source data context for the STTM layer being generated.

        Bronze: summarises the data profile JSON.
        Silver: summarises Bronze Parquet column metadata.
        Gold: summarises Silver Parquet column metadata.
        Always call this FIRST.
        """
        if profile_path:
            context = _prepare_bronze_context(profile_path)
            return json.dumps({"layer": "bronze", "profile": context}, default=str)
        if bronze_output_paths and bronze_sttm_path:
            context = _prepare_silver_context(bronze_output_paths, bronze_sttm_path)
            return json.dumps({"layer": "silver", "bronze_tables": context}, default=str)
        if silver_output_paths and silver_sttm_path:
            context = _prepare_gold_context(silver_output_paths, silver_sttm_path)
            return json.dumps({"layer": "gold", "silver_tables": context}, default=str)
        return json.dumps({"error": "No source context available"})

    @tool
    def generate_bronze_sttm_tool(confirmation: str = "execute") -> str:
        """Generate a complete Bronze STTM CSV from the raw financial data profile.

        Covers every source column with ingestion rules. Adds _load_timestamp and
        _source_file metadata rows. Does NOT add surrogate keys.
        Returns JSON: {"sttm_path": "...", "row_count": N}.
        """
        if not profile_path:
            return json.dumps({"error": "No profile_path available for Bronze STTM"})

        context = _prepare_bronze_context(profile_path)
        context_str = json.dumps(context, default=str)

        inner_prompt = (
            "Generate a complete Bronze STTM JSON array for FINANCIAL EXPENSE data.\n"
            f"Profile context:\n{context_str[:6000]}\n\n"
            "Financial domain rules:\n"
            "- transaction_date / date columns → transformation_logic: 'Cast to date format YYYY-MM-DD'\n"
            "- amount / debit / credit columns → transformation_logic: 'Cast to float/decimal'\n"
            "- category / description / account columns → transformation_logic: 'Convert to text format'\n"
            "- id / transaction_id columns → transformation_logic: 'Cast to integer or text ID'\n"
            "- Cover EVERY source column. Do not omit any.\n"
            "- Add _load_timestamp row and _source_file row.\n"
            "- No surrogate key in Bronze.\n"
            "Return ONLY a valid JSON array. Each row: "
            "source_schema, source_table, source_column, target_schema, target_table, "
            "target_column, transformation_type, transformation_logic. "
            "No markdown fences, no prose."
        )
        llm = _make_llm()
        response = llm.invoke(inner_prompt)
        raw = response.content if hasattr(response, "content") else str(response)
        rows = _parse_json_array(raw)

        sttm_path = str(STTM_DIR / f"sttm_bronze_{run_id[:8]}.csv")
        pd.DataFrame(rows).to_csv(sttm_path, index=False)
        scratchpad["sttm_path"] = sttm_path
        _logger.info(f"[{run_id[:8]}] Bronze STTM saved: {sttm_path} ({len(rows)} rows)")
        return json.dumps({"sttm_path": sttm_path, "row_count": len(rows)})

    @tool
    def generate_silver_sttm_tool(confirmation: str = "execute") -> str:
        """Generate a complete Silver STTM CSV from Bronze Parquet outputs.

        Covers every Bronze column with cleansing rules. Surrogate key as first row.
        Returns JSON: {"sttm_path": "...", "row_count": N}.
        """
        if not (bronze_output_paths and bronze_sttm_path):
            return json.dumps({"error": "No bronze_output_paths/bronze_sttm_path for Silver STTM"})

        context = _prepare_silver_context(bronze_output_paths, bronze_sttm_path)
        context_summary = "\n".join(
            f"Table: {t['filename']} | columns: {', '.join(t.get('columns', []))}"
            for t in context
        )

        inner_prompt = (
            "Generate a complete Silver STTM JSON array for FINANCIAL EXPENSE data.\n"
            "Context (Bronze tables and columns):\n"
            f"{context_summary[:3000]}\n\n"
            "Constraints:\n"
            "- Silver maps EVERY Bronze column — do NOT filter or omit.\n"
            "- First row MUST be the surrogate key: source_column='', "
            "target_column='pk_<stem>_silver_id', transformation_type='Indirect', "
            "transformation_logic='Auto-generated sequential surrogate primary key starting from 1'.\n"
            "Financial cleansing rules:\n"
            "- date / transaction_date: transformation_logic='Standardise date to YYYY-MM-DD, drop null'\n"
            "- amount / debit / credit: transformation_logic='Cast to float decimal, fill null with 0'\n"
            "- category: transformation_logic='Title case, fill null with Unknown, strip whitespace'\n"
            "- description: transformation_logic='Strip whitespace, fill null with empty string'\n"
            "- account / account_name: transformation_logic='Strip whitespace, fill null with Unknown'\n"
            "- id columns: transformation_logic='Type casting only'\n"
            "- _load_timestamp / _source_file: transformation_logic='Passthrough metadata'\n"
            "Output: ONLY a valid JSON array [{...}]. Each row: "
            "source_schema, source_table, source_column, target_schema, target_table, "
            "target_column, transformation_type, transformation_logic. "
            "No markdown fences, no prose."
        )
        llm = _make_llm()
        response = llm.invoke(inner_prompt)
        raw = response.content if hasattr(response, "content") else str(response)
        rows = _parse_json_array(raw)

        sttm_path = str(STTM_DIR / f"sttm_silver_{run_id[:8]}.csv")
        pd.DataFrame(rows).to_csv(sttm_path, index=False)
        scratchpad["sttm_path"] = sttm_path
        _logger.info(f"[{run_id[:8]}] Silver STTM saved: {sttm_path} ({len(rows)} rows)")
        return json.dumps({"sttm_path": sttm_path, "row_count": len(rows)})

    @tool
    def generate_gold_sttm_tool(confirmation: str = "execute") -> str:
        """Generate a complete Gold STTM CSV from Silver Parquet outputs.

        Defines analytics-ready tables with joins, aggregations (SUM amounts by
        category/month), and surrogate key. Intent-driven.
        Returns JSON: {"sttm_path": "...", "row_count": N}.
        """
        if not (silver_output_paths and silver_sttm_path):
            return json.dumps({"error": "No silver_output_paths/silver_sttm_path for Gold STTM"})
        if not business_intent:
            return json.dumps({"error": "business_intent required for Gold STTM"})

        context = _prepare_gold_context(silver_output_paths, silver_sttm_path)
        context_str = json.dumps(context, default=str)

        inner_prompt = (
            "Generate a complete Gold STTM JSON array for FINANCIAL EXPENSE analytics.\n"
            f"Business intent: {business_intent}\n"
            f"Silver metadata:\n{context_str[:6000]}\n\n"
            "Gold layer rules:\n"
            "- First row MUST be the surrogate key: source_column='', target_column='pk_gold_id', "
            "transformation_type='Indirect', transformation_logic='Auto-generated sequential surrogate primary key starting from 1'.\n"
            "- Build queryable analytics tables — do NOT pre-aggregate for the question.\n"
            "- Include ALL columns needed to answer the business intent (category, amount, date, account).\n"
            "- Preserve numeric columns (amount, total_amount) for aggregation by the Reporter.\n"
            "- If multiple Silver tables exist, define join rules on matching key columns.\n"
            "- Typical Gold tables for expense analytics:\n"
            "  * expense_summary: category + amount + date (for groupby/sum queries)\n"
            "  * monthly_trends: year_month + category + amount (for trend analysis)\n"
            "  Use actual Silver column names — only create tables the Silver data supports.\n"
            "Output: ONLY a valid JSON array [{...}]. Each row: "
            "source_schema, source_table, source_column, target_schema, target_table, "
            "target_column, transformation_type, transformation_logic. "
            "No markdown fences, no prose."
        )
        llm = _make_llm()
        response = llm.invoke(inner_prompt)
        raw = response.content if hasattr(response, "content") else str(response)
        rows = _parse_json_array(raw)

        sttm_path = str(STTM_DIR / f"sttm_gold_{run_id[:8]}.csv")
        pd.DataFrame(rows).to_csv(sttm_path, index=False)
        scratchpad["sttm_path"] = sttm_path
        _logger.info(f"[{run_id[:8]}] Gold STTM saved: {sttm_path} ({len(rows)} rows)")
        return json.dumps({"sttm_path": sttm_path, "row_count": len(rows)})

    return inspect_context_tool, generate_bronze_sttm_tool, generate_silver_sttm_tool, generate_gold_sttm_tool


def _run_sttm_agent(
    trace_name: str,
    run_id: str,
    task_description: str,
    tools: list,
    scratchpad: dict,
    audit_action: str,
    audit_kwargs: dict,
    expected_filename_fragment: str,
) -> str:
    trace = AgentTrace(trace_name, run_id)
    trace.set_input(**audit_kwargs)

    audit = AuditLogger(run_id)
    audit.log("sttm_generator", audit_action, **audit_kwargs)

    llm = _make_llm()
    agent = create_agent(llm, tools, system_prompt=STTM_AGENT_PROMPT)

    _logger.info(f"[{run_id[:8]}] STTM agent ({trace_name}) starting ({LLM_PROVIDER})")

    try:
        result = agent.invoke({"messages": [HumanMessage(content=task_description)]})
    except Exception as e:
        trace.fail(str(e))
        raise

    messages = result.get("messages", [])
    trace.extract_from_messages(messages)

    sttm_path = scratchpad.get("sttm_path", "")

    if not sttm_path:
        for msg in reversed(messages):
            content = getattr(msg, "content", "")
            if isinstance(content, str) and expected_filename_fragment in content:
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict) and "sttm_path" in parsed:
                        sttm_path = parsed["sttm_path"]
                        break
                except (json.JSONDecodeError, ValueError):
                    pass

    audit.log("sttm_generator", audit_action.replace("started", "completed"),
              output_file=sttm_path, status="success")
    trace.set_output(sttm_path=sttm_path).complete()
    _logger.info(f"[{run_id[:8]}] STTM agent ({trace_name}) done → {sttm_path}")
    return sttm_path


def generate_bronze_sttm(profile_path: str, run_id: str, task_description: str) -> str:
    """Bronze STTM agent entry point. Returns path to saved Bronze STTM CSV."""
    _logger.info(f"[{run_id[:8]}] Generating Bronze STTM")
    scratchpad: dict = {}
    tools = list(_make_sttm_tools(
        profile_path=profile_path,
        bronze_output_paths=None, bronze_sttm_path=None,
        silver_output_paths=None, silver_sttm_path=None,
        business_intent=None, run_id=run_id, scratchpad=scratchpad,
    ))
    return _run_sttm_agent(
        trace_name="sttm_bronze", run_id=run_id, task_description=task_description,
        tools=tools, scratchpad=scratchpad, audit_action="started_bronze",
        audit_kwargs={"profile_path": profile_path},
        expected_filename_fragment=f"sttm_bronze_{run_id[:8]}",
    )


def generate_silver_sttm(
    bronze_output_paths: list[str],
    bronze_sttm_path: str,
    run_id: str,
    task_description: str,
) -> str:
    """Silver STTM agent entry point. Returns path to saved Silver STTM CSV."""
    _logger.info(f"[{run_id[:8]}] Generating Silver STTM")
    scratchpad: dict = {}
    tools = list(_make_sttm_tools(
        profile_path=None,
        bronze_output_paths=bronze_output_paths, bronze_sttm_path=bronze_sttm_path,
        silver_output_paths=None, silver_sttm_path=None,
        business_intent=None, run_id=run_id, scratchpad=scratchpad,
    ))
    return _run_sttm_agent(
        trace_name="sttm_silver", run_id=run_id, task_description=task_description,
        tools=tools, scratchpad=scratchpad, audit_action="started_silver",
        audit_kwargs={"bronze_paths": bronze_output_paths},
        expected_filename_fragment=f"sttm_silver_{run_id[:8]}",
    )


def generate_gold_sttm(
    silver_output_paths: list[str],
    silver_sttm_path: str,
    business_intent: str,
    run_id: str,
    task_description: str,
) -> str:
    """Gold STTM agent entry point. Returns path to saved Gold STTM CSV."""
    _logger.info(f"[{run_id[:8]}] Generating Gold STTM | intent: {business_intent[:80]}")
    scratchpad: dict = {}
    tools = list(_make_sttm_tools(
        profile_path=None,
        bronze_output_paths=None, bronze_sttm_path=None,
        silver_output_paths=silver_output_paths, silver_sttm_path=silver_sttm_path,
        business_intent=business_intent, run_id=run_id, scratchpad=scratchpad,
    ))
    return _run_sttm_agent(
        trace_name="sttm_gold", run_id=run_id, task_description=task_description,
        tools=tools, scratchpad=scratchpad, audit_action="started_gold",
        audit_kwargs={"silver_paths": silver_output_paths, "business_intent": business_intent},
        expected_filename_fragment=f"sttm_gold_{run_id[:8]}",
    )
