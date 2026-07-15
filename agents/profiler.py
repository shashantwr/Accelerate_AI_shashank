"""Data profiling AI agent — autonomous ReAct version.

Profiles uploaded financial CSV files (transactions, budgets, etc.) and
produces a combined JSON profile used by the STTM generator.

I/O contract:
    profile_dataset(file_path, run_id, task_description) -> str
    profile_multiple_datasets(file_paths, run_id, task_description) -> str
"""

import json
import os
import pandas as pd
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from core.config import PROFILES_DIR, LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL, GOOGLE_API_KEY, GEMINI_MODEL
from core.audit import AuditLogger
from core.observability import AgentTrace
from core.audit import get_logger

_logger = get_logger("fin_expenses.profiler")


PROFILER_AGENT_PROMPT = """You are an autonomous Financial Data Analyst specialising in profiling
expense and transaction datasets for Medallion data pipelines.

## Your operating mode — follow this EXACT sequence every time

1. THINK: Read the task. Identify the financial datasets, the business intent, and what
   quality observations will matter downstream (date formats, amount signs, category cardinality).

2. INSPECT: Call inspect_files_tool FIRST. Preview file shapes, column names, dtypes,
   and sample values.

3. PLAN: Identify:
   - Which columns carry financial meaning (dates, amounts, categories, account IDs)?
   - Which column pairs are candidate join keys across datasets?
   - Quality issues (nulls, mixed signs for debits/credits, inconsistent categories)?

4. ACT: Call profiler_tool for full column-level statistics.

5. VERIFY: Produce the final semantic analysis JSON and confirm output was saved.

## Final output format (ONLY valid JSON — no markdown, no prose)
{
  "semantic_meanings": {
    "dataset_name": { "column_name": "short semantic description" }
  },
  "join_keys": [
    {
      "left_dataset": "name", "left_column": "col",
      "right_dataset": "name", "right_column": "col",
      "confidence": "high|medium|low"
    }
  ],
  "quality_notes": ["observation 1", "observation 2"]
}"""


def _inspect_files(file_paths: list[str]) -> dict:
    summary = {}
    for fp in file_paths:
        try:
            df = pd.read_csv(fp)
        except Exception as e:
            summary[os.path.basename(fp)] = {"error": str(e)}
            continue
        name = os.path.basename(fp).replace(".csv", "")
        col_previews = {}
        for col in df.columns:
            col_previews[col] = {
                "dtype": str(df[col].dtype),
                "sample_values": df[col].dropna().head(3).tolist(),
                "null_count": int(df[col].isnull().sum()),
            }
        summary[name] = {
            "file": fp,
            "rows": df.shape[0],
            "columns": df.shape[1],
            "column_preview": col_previews,
        }
    return summary


def _compute_stats(file_paths: list[str]) -> dict:
    combined_profile: dict = {"files": [], "datasets": {}}
    for fp in file_paths:
        try:
            df = pd.read_csv(fp)
        except Exception as e:
            _logger.warning(f"Could not read {fp}: {e}")
            continue
        dataset_name = os.path.basename(fp).replace(".csv", "")
        combined_profile["files"].append(fp)
        ds_profile: dict = {
            "file": fp,
            "shape": {"rows": df.shape[0], "columns": df.shape[1]},
            "columns": {},
        }
        for col in df.columns:
            col_info: dict = {
                "dtype": str(df[col].dtype),
                "null_count": int(df[col].isnull().sum()),
                "null_pct": round(df[col].isnull().mean() * 100, 2),
                "unique_count": int(df[col].nunique()),
            }
            if df[col].dtype in ["int64", "float64"]:
                col_info["min"] = float(df[col].min()) if not df[col].isnull().all() else None
                col_info["max"] = float(df[col].max()) if not df[col].isnull().all() else None
                col_info["mean"] = float(df[col].mean()) if not df[col].isnull().all() else None
            else:
                col_info["sample_values"] = df[col].dropna().head(5).tolist()
            ds_profile["columns"][col] = col_info
        combined_profile["datasets"][dataset_name] = ds_profile
    return combined_profile


def _make_profiler_tools(file_paths: list[str], run_id: str):

    @tool
    def inspect_files_tool(confirmation: str = "execute") -> str:
        """Preview uploaded CSV files to understand structure before full profiling.

        Returns a JSON summary of each file's shape, column names, dtypes, and 3 sample
        values per column. Call this FIRST to form your profiling and analysis plan.
        """
        return json.dumps(_inspect_files(file_paths), default=str)

    @tool
    def profiler_tool(confirmation: str = "execute") -> str:
        """Compute full column-level statistics for all uploaded CSV datasets.

        Reads each CSV and computes dtype, null count, null %, unique count, sample
        values, and numeric distributions (min/max/mean). Returns a JSON statistics
        object covering all datasets. Call this AFTER inspect_files_tool.
        """
        return json.dumps(_compute_stats(file_paths), default=str)

    return inspect_files_tool, profiler_tool


def _make_llm():
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(api_key=GOOGLE_API_KEY, model=GEMINI_MODEL)


def profile_dataset(file_path: str, run_id: str, task_description: str) -> str:
    return profile_multiple_datasets([file_path], run_id, task_description)


def profile_multiple_datasets(file_paths: list[str], run_id: str, task_description: str) -> str:
    """Profile one or more financial CSV files and save a combined JSON profile.

    Returns:
        str: Path to the saved combined profile JSON.
    """
    trace = AgentTrace("profiler", run_id)
    trace.set_input(file_paths=file_paths)

    audit = AuditLogger(run_id)
    _logger.info(f"[{run_id[:8]}] Profiler started | files: {file_paths}")
    audit.log("profiler", "started_multi", input_files=file_paths)

    inspect_tool, stats_tool = _make_profiler_tools(file_paths, run_id)
    llm = _make_llm()

    _logger.debug(f"[{run_id[:8]}] Running profiler ReAct agent ({LLM_PROVIDER})")
    agent = create_agent(llm, [inspect_tool, stats_tool], system_prompt=PROFILER_AGENT_PROMPT)

    try:
        result = agent.invoke({"messages": [HumanMessage(content=task_description)]})
    except Exception as e:
        trace.fail(str(e))
        raise

    messages = result.get("messages", [])
    trace.extract_from_messages(messages)

    raw_stats: dict = {}
    analysis: dict = {}

    for msg in messages:
        content = getattr(msg, "content", "")
        if not isinstance(content, str):
            continue
        text = content
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif text.strip().startswith("```"):
            text = text.strip().lstrip("`").strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                if "datasets" in parsed and "files" in parsed:
                    raw_stats = parsed
                elif any(k in parsed for k in ("semantic_meanings", "join_keys", "quality_notes")):
                    analysis = parsed
        except (json.JSONDecodeError, ValueError):
            continue

    if not raw_stats:
        _logger.warning(f"[{run_id[:8]}] Profiler recomputing stats locally")
        raw_stats = _compute_stats(file_paths)

    combined_profile = raw_stats
    combined_profile["analysis"] = analysis if analysis else {}

    profile_filename = f"profile_combined_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
    profile_path = str(PROFILES_DIR / profile_filename)
    _logger.info(f"[{run_id[:8]}] Saving profile → {profile_path}")
    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(combined_profile, f, indent=2)

    audit.log("profiler", "completed_multi", output_file=profile_path)
    trace.set_output(profile_path=profile_path).complete()
    _logger.info(f"[{run_id[:8]}] Profiler done → {profile_path}")
    return profile_path
