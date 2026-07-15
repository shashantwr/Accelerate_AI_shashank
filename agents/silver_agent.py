"""Silver layer AI agent — autonomous ReAct version.

Cleanses Bronze financial Parquet files: handles nulls, deduplicates,
standardises date formats, normalises amount signs, injects surrogate keys.

I/O contract:
    execute_silver(input_files, sttm_path, run_id, task_description) -> list[str]
"""

import os
import json
import pandas as pd
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from core.config import SILVER_DIR, LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL, GOOGLE_API_KEY, GEMINI_MODEL
from core.audit import AuditLogger
from core.observability import AgentTrace
from core.audit import get_logger

_logger = get_logger("fin_expenses.silver")


SILVER_AGENT_PROMPT = """You are an autonomous Data Quality Engineer for a Financial Expense pipeline.
You receive a goal from the orchestrator, inspect Bronze Parquet inputs and STTM rules,
form a concrete cleansing plan, execute it, and verify your output.

## Operating sequence (follow EXACTLY)

1. THINK: Identify Bronze Parquet inputs, STTM path, and what Silver should produce.
2. INSPECT: Call inspect_task_tool FIRST — previews Bronze schemas and STTM rules.
3. PLAN: Per column — null handling, type casting, date standardisation, deduplication?
4. ACT: Call silver_ingestion_tool to execute cleansing across all Bronze files.
5. VERIFY: Confirm Silver Parquet paths and report cleansing applied.

## Tools
- inspect_task_tool: Preview Bronze schemas and STTM rules. Call FIRST.
- silver_ingestion_tool: Execute Silver cleansing. Returns JSON list of output paths."""


def _inspect_task(input_files: list[str], sttm_path: str) -> dict:
    sttm_df = pd.read_csv(sttm_path)
    sttm_df.columns = [c.strip() for c in sttm_df.columns]
    col_map = {}
    lower_cols = {c.lower(): c for c in sttm_df.columns}

    def find(opts):
        for opt in opts:
            if opt in lower_cols:
                return lower_cols[opt]
        return None

    mapping_candidates = {
        "source_table": ["source_table", "source table", "table"],
        "source_column": ["source_column", "source column", "source"],
        "target_column": ["target_column", "target column", "target", "target_col"],
        "transformation_type": ["transformation_type", "transformation type", "type"],
        "transformation_logic": ["transformation_logic", "transformation logic", "logic"],
    }
    for canonical, opts in mapping_candidates.items():
        found = find([o.lower() for o in opts])
        if found and found != canonical:
            col_map[found] = canonical
    if col_map:
        sttm_df = sttm_df.rename(columns=col_map)
    sttm_df = sttm_df.fillna("")

    file_summaries = []
    for fp in input_files:
        try:
            df = pd.read_parquet(fp)
            col_info = {
                col: {
                    "dtype": str(df[col].dtype),
                    "null_count": int(df[col].isnull().sum()),
                    "sample_values": df[col].dropna().head(3).tolist(),
                }
                for col in df.columns
            }
            file_summaries.append({
                "file": os.path.basename(fp),
                "rows": df.shape[0],
                "columns": list(df.columns),
                "column_info": col_info,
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


def _apply_silver_rules(input_files: list[str], sttm_path: str, run_id: str) -> list[str]:
    audit = AuditLogger(run_id)
    audit.log("silver_agent", "started", input_files=input_files, sttm_path=sttm_path)

    sttm_df = pd.read_csv(sttm_path).fillna("")
    output_paths = []

    for file_path in input_files:
        df = pd.read_parquet(file_path)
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

            if source_col and target_col and source_col in df.columns and source_col != target_col:
                df = df.rename(columns={source_col: target_col})

            working_col = target_col if target_col in df.columns else source_col

            if "deduplic" in logic:
                subset = [working_col] if working_col in df.columns else None
                df = df.drop_duplicates(subset=subset)
                continue

            if not working_col or working_col not in df.columns:
                continue

            try:
                if "drop null" in logic or "remove null" in logic:
                    df = df.dropna(subset=[working_col])
                elif "fill null" in logic and "mean" in logic:
                    df[working_col] = df[working_col].fillna(
                        pd.to_numeric(df[working_col], errors="coerce").mean()
                    )
                elif "fill null" in logic and "median" in logic:
                    df[working_col] = df[working_col].fillna(
                        pd.to_numeric(df[working_col], errors="coerce").median()
                    )
                elif "fill null" in logic and "mode" in logic:
                    mode_val = df[working_col].mode()
                    if not mode_val.empty:
                        df[working_col] = df[working_col].fillna(mode_val.iloc[0])
                elif "fill null" in logic or "default" in logic:
                    df[working_col] = df[working_col].fillna("")

                if "date" in logic or "datetime" in logic:
                    _date_fmts = [
                        "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y",
                        "%Y%m%d", "%d-%b-%Y", "%d-%B-%Y",
                        "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                        "%m-%d-%Y", "%d.%m.%Y",
                    ]
                    _parsed = None
                    for _fmt in _date_fmts:
                        try:
                            _try = pd.to_datetime(df[working_col], format=_fmt, errors="coerce")
                            if _try.notna().sum() > 0:
                                _parsed = _try
                                break
                        except Exception:
                            continue
                    df[working_col] = _parsed if _parsed is not None else pd.to_datetime(
                        df[working_col], errors="coerce"
                    )
                elif "integer" in logic:
                    df[working_col] = pd.to_numeric(df[working_col], errors="coerce").astype("Int64")
                elif "float" in logic or "decimal" in logic or "numeric" in logic or "amount" in logic:
                    df[working_col] = pd.to_numeric(df[working_col], errors="coerce")
                elif "text" in logic:
                    df[working_col] = df[working_col].astype(str)

                if "lowercase" in logic:
                    df[working_col] = df[working_col].astype(str).str.lower()
                elif "uppercase" in logic:
                    df[working_col] = df[working_col].astype(str).str.upper()
                elif "title case" in logic:
                    df[working_col] = df[working_col].astype(str).str.title()
                if "strip" in logic or "trim" in logic:
                    df[working_col] = df[working_col].astype(str).str.strip()
            except (ValueError, TypeError):
                pass

        pk_col = f"pk_{file_stem}_silver_id"
        if pk_col not in df.columns:
            df.insert(0, pk_col, range(1, len(df) + 1))

        if "target_column" in file_rules.columns:
            approved_target_cols = set(file_rules["target_column"].unique())
        else:
            approved_target_cols = set()
        columns_to_keep = [
            c for c in df.columns
            if c in approved_target_cols or c.startswith("_") or c.startswith("pk_")
        ]
        if pk_col in columns_to_keep:
            columns_to_keep.remove(pk_col)
            columns_to_keep.insert(0, pk_col)
        df = df[columns_to_keep]

        filename = os.path.basename(file_path).replace("_bronze.parquet", "_silver.parquet")
        output_path = str(SILVER_DIR / filename)
        df.to_parquet(output_path, index=False)
        output_paths.append(output_path)
        _logger.info(f"[{run_id[:8]}] Silver: {file_name} → {output_path} shape={df.shape}")
        audit.log(
            "silver_agent", "file_processed",
            input_file=file_path, output_file=output_path,
            input_shape=list(original_shape), output_shape=list(df.shape),
        )

    audit.log("silver_agent", "completed", output_files=output_paths, status="success")
    return output_paths


def _make_silver_tools(input_files: list[str], sttm_path: str, run_id: str):

    @tool
    def inspect_task_tool(confirmation: str = "execute") -> str:
        """Preview Bronze Parquet input schemas and STTM cleansing rules.

        Returns a JSON summary of each Bronze file's columns, dtypes, nulls,
        sample values, and all STTM cleansing rules. Call this FIRST.
        """
        return json.dumps(_inspect_task(input_files, sttm_path), default=str)

    @tool
    def silver_ingestion_tool(confirmation: str = "execute") -> str:
        """Execute the full Silver layer cleansing workflow using approved STTM rules.

        Applies null handling, deduplication, type casting, text normalisation,
        injects surrogate keys, filters to approved columns, writes Silver Parquet.
        Returns a JSON list of output file paths.
        """
        output_paths = _apply_silver_rules(input_files, sttm_path, run_id)
        return json.dumps(output_paths)

    return inspect_task_tool, silver_ingestion_tool


def _make_llm():
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(api_key=GOOGLE_API_KEY, model=GEMINI_MODEL)


def execute_silver(
    input_files: list[str],
    sttm_path: str,
    run_id: str,
    task_description: str,
) -> list[str]:
    """Silver AI agent entry point.

    Returns:
        list[str]: Silver Parquet output file paths.
    """
    trace = AgentTrace("silver_agent", run_id)
    trace.set_input(input_files=input_files, sttm_path=sttm_path)

    inspect_tool, ingestion_tool = _make_silver_tools(input_files, sttm_path, run_id)
    llm = _make_llm()

    _logger.info(f"[{run_id[:8]}] Silver agent starting ({LLM_PROVIDER})")
    agent = create_agent(llm, [inspect_tool, ingestion_tool], system_prompt=SILVER_AGENT_PROMPT)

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
    _logger.info(f"[{run_id[:8]}] Silver agent done | outputs: {output_paths}")
    return output_paths
