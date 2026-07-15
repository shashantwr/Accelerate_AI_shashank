"""Bronze layer AI agent — autonomous ReAct version.

Ingests raw financial CSV files (transactions, budgets) into Bronze Parquet
with STTM-driven column renames, type casts, and lineage metadata.

I/O contract:
    execute_bronze(input_files, sttm_path, run_id, task_description) -> list[str]
"""

import os
import json
import pandas as pd
from datetime import datetime, timezone
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from core.config import BRONZE_DIR, LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL, GOOGLE_API_KEY, GEMINI_MODEL
from core.audit import AuditLogger
from core.observability import AgentTrace
from core.audit import get_logger

_logger = get_logger("fin_expenses.bronze")


BRONZE_AGENT_PROMPT = """You are an autonomous Data Ingestion Engineer for a Financial Expense pipeline.
You receive a goal from the orchestrator, inspect input files and STTM rules, form
a concrete ingestion plan, execute it, and verify your output.

## Operating sequence (follow EXACTLY)

1. THINK: Identify input files, STTM path, and what Bronze should produce.
2. INSPECT: Call inspect_task_tool FIRST — previews CSV shapes and STTM rules.
3. PLAN: For each file, which columns rename, which type-cast, which metadata inject?
4. ACT: Call bronze_ingestion_tool to execute ingestion across all files.
5. VERIFY: Confirm Bronze Parquet paths returned and summarise what was ingested.

## Tools
- inspect_task_tool: Preview input CSV shapes and STTM rules. Call FIRST.
- bronze_ingestion_tool: Execute full Bronze ingestion. Returns JSON list of output paths."""


def _inspect_task(input_files: list[str], sttm_path: str) -> dict:
    sttm_df = pd.read_csv(sttm_path).fillna("")
    file_summaries = []
    for fp in input_files:
        try:
            df = pd.read_csv(fp)
            file_summaries.append({
                "file": os.path.basename(fp),
                "rows": df.shape[0],
                "columns": list(df.columns),
            })
        except Exception as e:
            file_summaries.append({"file": os.path.basename(fp), "error": str(e)})

    rules_summary = [
        {
            "source_table": str(row.get("source_table", "")),
            "source_column": str(row.get("source_column", "")),
            "target_column": str(row.get("target_column", "")),
            "transformation_type": str(row.get("transformation_type", "")),
            "transformation_logic": str(row.get("transformation_logic", "")),
        }
        for _, row in sttm_df.iterrows()
    ]

    return {
        "files": file_summaries,
        "sttm_rules": rules_summary,
        "total_files": len(input_files),
        "total_rules": len(rules_summary),
    }


def _apply_bronze_rules(input_files: list[str], sttm_path: str, run_id: str) -> list[str]:
    audit = AuditLogger(run_id)
    audit.log("bronze_agent", "started", input_files=input_files, sttm_path=sttm_path)

    sttm_df = pd.read_csv(sttm_path).fillna("")
    output_paths = []

    for file_path in input_files:
        df = pd.read_csv(file_path)
        original_shape = df.shape
        file_name = os.path.basename(file_path)
        file_stem = os.path.splitext(file_name)[0]
        file_rules = (
            sttm_df[sttm_df["source_table"].astype(str).isin(["", file_name, file_stem])]
            if "source_table" in sttm_df.columns
            else sttm_df
        )

        for _, rule in file_rules.iterrows():
            source_col = str(rule.get("source_column", "")).strip()
            target_col = str(rule.get("target_column", "")).strip()
            logic = str(rule.get("transformation_logic", "")).lower()

            if target_col and target_col.lower() in {"_load_timestamp", "load_timestamp"}:
                df[target_col] = datetime.now(timezone.utc).isoformat()
                continue
            if target_col and target_col.lower() in {"_source_file", "source_file"}:
                df[target_col] = file_path
                continue
            if source_col and target_col and source_col in df.columns and source_col != target_col:
                df = df.rename(columns={source_col: target_col})

            working_col = target_col if target_col in df.columns else source_col
            if not working_col or working_col not in df.columns:
                continue

            try:
                if "text format" in logic or ("convert" in logic and "text" in logic):
                    df[working_col] = df[working_col].astype(str)
                elif "integer" in logic or "whole number" in logic:
                    df[working_col] = pd.to_numeric(df[working_col], errors="coerce").astype("Int64")
                elif "float" in logic or "decimal" in logic or "numeric" in logic or "amount" in logic:
                    df[working_col] = pd.to_numeric(df[working_col], errors="coerce")
                elif "date" in logic or "datetime" in logic:
                    df[working_col] = pd.to_datetime(df[working_col], errors="coerce")
            except (ValueError, TypeError):
                pass

        if "_load_timestamp" not in df.columns:
            df["_load_timestamp"] = datetime.now(timezone.utc).isoformat()
        if "_source_file" not in df.columns:
            df["_source_file"] = file_path

        filename = os.path.basename(file_path).replace(".csv", "_bronze.parquet")
        output_path = str(BRONZE_DIR / filename)
        df.to_parquet(output_path, index=False)
        output_paths.append(output_path)
        _logger.info(f"[{run_id[:8]}] Bronze: {file_name} → {output_path} shape={df.shape}")
        audit.log(
            "bronze_agent", "file_processed",
            input_file=file_path, output_file=output_path,
            input_shape=list(original_shape), output_shape=list(df.shape),
        )

    audit.log("bronze_agent", "completed", output_files=output_paths, status="success")
    return output_paths


def _make_bronze_tools(input_files: list[str], sttm_path: str, run_id: str):

    @tool
    def inspect_task_tool(confirmation: str = "execute") -> str:
        """Preview input CSV files and STTM transformation rules before executing ingestion.

        Returns a JSON summary of each file's shape and columns, plus all STTM rules.
        Call this FIRST to understand what you are ingesting and form your plan.
        """
        return json.dumps(_inspect_task(input_files, sttm_path), default=str)

    @tool
    def bronze_ingestion_tool(confirmation: str = "execute") -> str:
        """Execute the full Bronze layer ingestion using the approved STTM rules.

        Reads each raw CSV, applies column renaming, type normalisation, and metadata
        injection (_load_timestamp, _source_file), then writes Bronze Parquet artifacts.
        Returns a JSON list of output file paths.
        """
        output_paths = _apply_bronze_rules(input_files, sttm_path, run_id)
        return json.dumps(output_paths)

    return inspect_task_tool, bronze_ingestion_tool


def _make_llm():
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(api_key=GOOGLE_API_KEY, model=GEMINI_MODEL)


def execute_bronze(
    input_files: list[str],
    sttm_path: str,
    run_id: str,
    task_description: str,
) -> list[str]:
    """Bronze AI agent entry point.

    Returns:
        list[str]: Bronze Parquet output file paths.
    """
    trace = AgentTrace("bronze_agent", run_id)
    trace.set_input(input_files=input_files, sttm_path=sttm_path)

    inspect_tool, ingestion_tool = _make_bronze_tools(input_files, sttm_path, run_id)
    llm = _make_llm()

    _logger.info(f"[{run_id[:8]}] Bronze agent starting ({LLM_PROVIDER})")
    agent = create_agent(llm, [inspect_tool, ingestion_tool], system_prompt=BRONZE_AGENT_PROMPT)

    try:
        result = agent.invoke({"messages": [HumanMessage(content=task_description)]})
    except Exception as e:
        trace.fail(str(e))
        raise

    messages = result.get("messages", [])
    trace.extract_from_messages(messages)

    output_paths: list[str] = []
    for msg in reversed(messages):
        content = getattr(msg, "content", "")
        if isinstance(content, str):
            try:
                parsed = json.loads(content)
                if isinstance(parsed, list) and all(isinstance(p, str) for p in parsed):
                    output_paths = parsed
                    break
            except (json.JSONDecodeError, ValueError):
                continue

    trace.set_output(output_paths=output_paths).complete()
    _logger.info(f"[{run_id[:8]}] Bronze agent done | outputs: {output_paths}")
    return output_paths
