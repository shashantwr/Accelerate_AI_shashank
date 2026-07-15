"""Gold layer AI agent — autonomous ReAct version.

Materialises analytics-ready expense tables from Silver Parquet:
category-level aggregations, monthly trends, budget vs actual comparisons.

I/O contract:
    execute_gold(input_files, sttm_path, run_id, task_description) -> list[str]
"""

import os
import json
import pandas as pd
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from core.config import GOLD_DIR, LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL, GOOGLE_API_KEY, GEMINI_MODEL
from core.audit import AuditLogger
from core.observability import AgentTrace
from core.audit import get_logger

_logger = get_logger("fin_expenses.gold")


GOLD_AGENT_PROMPT = """You are an autonomous Analytics Engineer for a Financial Expense pipeline.
You receive a goal from the orchestrator, inspect Silver Parquet inputs and Gold STTM rules,
form a materialisation plan, execute it, and verify your output.

## Operating sequence (follow EXACTLY)

1. THINK: Identify Silver inputs, STTM path, business intent, and Gold target tables needed.
2. INSPECT: Call inspect_task_tool FIRST — previews Silver schemas and STTM rules by target table.
3. PLAN: Which tables join? Which columns aggregate (sum amounts, count transactions)?
4. ACT: Call gold_ingestion_tool to materialise all Gold target tables.
5. VERIFY: Confirm Gold Parquet paths and report rows per table.

## Tools
- inspect_task_tool: Preview Silver schemas and STTM rules grouped by target table. Call FIRST.
- gold_ingestion_tool: Execute Gold materialisation. Returns JSON list of output paths."""


def _inspect_task(input_files: list[str], sttm_path: str) -> dict:
    sttm_df = pd.read_csv(sttm_path).fillna("")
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

    rules_by_target: dict = {}
    for _, row in sttm_df.iterrows():
        target = str(row.get("target_table", "unknown")).strip()
        if target not in rules_by_target:
            rules_by_target[target] = []
        rules_by_target[target].append({
            "source_table": str(row.get("source_table", "")),
            "source_column": str(row.get("source_column", "")),
            "target_column": str(row.get("target_column", "")),
            "transformation_type": str(row.get("transformation_type", "")),
            "transformation_logic": str(row.get("transformation_logic", "")),
        })

    return {
        "silver_files": file_summaries,
        "gold_target_tables": list(rules_by_target.keys()),
        "rules_by_target_table": rules_by_target,
        "total_files": len(input_files),
        "total_target_tables": len(rules_by_target),
        "total_rules": len(sttm_df),
    }


def _apply_gold_rules(input_files: list[str], sttm_path: str, run_id: str) -> list[str]:
    audit = AuditLogger(run_id)
    audit.log("gold_agent", "started", input_files=input_files, sttm_path=sttm_path)

    sttm_df = pd.read_csv(sttm_path).fillna("")

    source_dataframes = {}
    for file_path in input_files:
        source_name = os.path.basename(file_path).replace("_silver.parquet", "")
        source_dataframes[source_name] = pd.read_parquet(file_path)

    _logger.info(f"[{run_id[:8]}] Gold: loaded {len(source_dataframes)} Silver tables: {list(source_dataframes.keys())}")

    target_tables = sttm_df.groupby("target_table")
    _logger.info(f"[{run_id[:8]}] Gold: creating {len(target_tables)} target tables")

    output_paths = []

    for target_table_name, table_rules in target_tables:
        target_table_name = str(target_table_name).strip()
        if not target_table_name:
            continue

        source_tables_needed = table_rules["source_table"].unique()
        source_tables_needed = [
            str(s).strip().replace("_silver.parquet", "").replace("_silver", "")
            for s in source_tables_needed if str(s).strip()
        ]
        available_sources = {
            src: source_dataframes[src]
            for src in source_tables_needed
            if src in source_dataframes
        }

        if not available_sources:
            _logger.warning(f"[{run_id[:8]}] Gold: no source data for {target_table_name}, skipping")
            continue

        df = list(available_sources.values())[0].copy()

        if len(available_sources) > 1:
            for source_name, source_df in list(available_sources.items())[1:]:
                common_cols = [col for col in df.columns if col in source_df.columns]
                metadata_cols = {"_load_timestamp", "_source_file"}
                id_cols = [
                    col for col in common_cols
                    if (col.endswith("_id") or col == "id") and col not in metadata_cols
                ]
                if id_cols:
                    df = df.merge(source_df, on=id_cols, how="outer", suffixes=("", "_dup"))
                    dup_cols = [col for col in df.columns if col.endswith("_dup")]
                    if dup_cols:
                        df = df.drop(columns=dup_cols)
                else:
                    df = pd.concat([df, source_df], ignore_index=True, sort=False)

        group_by_cols: list[str] = []
        agg_map: dict[str, str] = {}
        rename_map: dict[str, str] = {}

        for _, rule in table_rules.iterrows():
            source_col = str(rule.get("source_column", "")).strip()
            target_col = str(rule.get("target_column", "")).strip()
            logic = str(rule.get("transformation_logic", "")).lower()
            transformation_type = str(rule.get("transformation_type", "")).lower()

            if source_col and target_col and source_col in df.columns and source_col != target_col:
                rename_map[source_col] = target_col

            if source_col and source_col in df.columns and (
                transformation_type == "direct" or "group by" in logic
            ):
                if source_col not in group_by_cols:
                    group_by_cols.append(source_col)

            if source_col and source_col in df.columns:
                if "sum" in logic:
                    agg_map[source_col] = "sum"
                elif "average" in logic or "avg" in logic or "mean" in logic:
                    agg_map[source_col] = "mean"
                elif "count" in logic:
                    agg_map[source_col] = "count"
                elif "max" in logic:
                    agg_map[source_col] = "max"
                elif "min" in logic:
                    agg_map[source_col] = "min"

        if rename_map:
            valid_renames = {s: t for s, t in rename_map.items() if s in df.columns}
            if valid_renames:
                df = df.rename(columns=valid_renames)
                group_by_cols = [rename_map.get(col, col) for col in group_by_cols]
                agg_map = {rename_map.get(col, col): func for col, func in agg_map.items()}

        valid_group_by = [col for col in group_by_cols if col in df.columns]
        valid_agg_map = {col: func for col, func in agg_map.items() if col in df.columns}
        if valid_group_by and valid_agg_map:
            agg_only = {col: func for col, func in valid_agg_map.items() if col not in valid_group_by}
            if agg_only:
                df = df.groupby(valid_group_by, dropna=False, as_index=False).agg(agg_only)

        target_columns = set(table_rules["target_column"].unique())
        columns_to_keep = [
            c for c in df.columns
            if c in target_columns or c.startswith("_") or c.startswith("pk_")
        ]
        if columns_to_keep:
            df = df[columns_to_keep]

        pk_col = "pk_gold_id"
        if pk_col not in df.columns:
            df.insert(0, pk_col, range(1, len(df) + 1))

        output_filename = f"{target_table_name}.parquet"
        output_path = str(GOLD_DIR / output_filename)
        df.to_parquet(output_path, index=False)
        output_paths.append(output_path)
        _logger.info(f"[{run_id[:8]}] Gold: created {target_table_name} shape={df.shape}")
        audit.log("gold_agent", "table_created", target_table=target_table_name,
                  output_file=output_path, shape=list(df.shape))

    audit.log("gold_agent", "completed", output_files=output_paths,
              table_count=len(output_paths), status="success")
    return output_paths


def _make_gold_tools(input_files: list[str], sttm_path: str, run_id: str):

    @tool
    def inspect_task_tool(confirmation: str = "execute") -> str:
        """Preview Silver Parquet schemas and Gold STTM materialisation rules.

        Returns JSON with Silver file schemas and STTM rules grouped by Gold target table.
        Call this FIRST to understand what needs to be materialised.
        """
        return json.dumps(_inspect_task(input_files, sttm_path), default=str)

    @tool
    def gold_ingestion_tool(confirmation: str = "execute") -> str:
        """Execute the full Gold layer materialisation using the approved STTM rules.

        Loads Silver Parquet files, applies joins/renames/aggregations, injects
        surrogate keys (pk_gold_id), and writes Gold Parquet artifacts.
        Returns a JSON list of output file paths.
        """
        output_paths = _apply_gold_rules(input_files, sttm_path, run_id)
        return json.dumps(output_paths)

    return inspect_task_tool, gold_ingestion_tool


def _make_llm():
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(api_key=GOOGLE_API_KEY, model=GEMINI_MODEL)


def execute_gold(
    input_files: list[str],
    sttm_path: str,
    run_id: str,
    task_description: str,
) -> list[str]:
    """Gold AI agent entry point.

    Returns:
        list[str]: Gold Parquet output file paths.
    """
    trace = AgentTrace("gold_agent", run_id)
    trace.set_input(input_files=input_files, sttm_path=sttm_path)

    inspect_tool, ingestion_tool = _make_gold_tools(input_files, sttm_path, run_id)
    llm = _make_llm()

    _logger.info(f"[{run_id[:8]}] Gold agent starting ({LLM_PROVIDER})")
    agent = create_agent(llm, [inspect_tool, ingestion_tool], system_prompt=GOLD_AGENT_PROMPT)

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
    _logger.info(f"[{run_id[:8]}] Gold agent done | outputs: {output_paths}")
    return output_paths
