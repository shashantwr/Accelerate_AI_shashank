"""Financial Reporting AI agent — autonomous ReAct version.

Inspects Gold expense tables, runs DuckDB SQL to answer the business question,
and renders a self-contained HTML report with Plotly charts.

I/O contract:
    generate_report(gold_files, business_intent, run_id, task_description) -> str
"""

import json
import pandas as pd
import duckdb
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from core.config import LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL, GOOGLE_API_KEY, GEMINI_MODEL, REPORTS_DIR
from core.audit import AuditLogger
from core.observability import AgentTrace
from core.memory import store_document
from core.audit import get_logger

_logger = get_logger("fin_expenses.reporter")


REPORTER_AGENT_PROMPT = """You are an autonomous Senior Financial Analyst specialising in expense analysis
and business intelligence reporting from Gold-layer financial data.

## Operating sequence (follow EXACTLY)

1. THINK: Identify the business question, available Gold tables, and analysis type
   (category spend, monthly trend, over-budget comparison, top expenses).

2. INSPECT: Call inspect_gold_tables_tool FIRST — preview each table's schema and
   3 sample rows. State which tables and columns directly answer the question.

3. PLAN: What SQL approach answers the question? What chart type visualises it?
   (bar for category comparison, line for trends, pie for share breakdown)

4. ACT (two steps in order):
   a. Call load_gold_data_tool to register tables in DuckDB.
   b. Call execute_query_tool(sql_query=<your_sql>) to run the query.

5. VERIFY & RESPOND: Return ONLY a valid JSON object (no fences, no prose).

## Output format
{
  "direct_answer": {
    "question": "Restate the business question",
    "answer": "Direct answer with specific numbers",
    "why": "Evidence from the data",
    "approach": "SQL query and analytical method used"
  },
  "charts": [
    {
      "type": "bar|line|pie|scatter",
      "title": "Chart title",
      "x_column": "column name (bar/line/scatter)",
      "y_column": "column name (bar/line/scatter)",
      "labels_column": "column name (pie only)",
      "values_column": "column name (pie only)",
      "reason": "Why this chart answers the question"
    }
  ],
  "detailed_analysis": "2-3 paragraphs of financial insights and spending patterns"
}

## Rules
- Use 1-2 charts that DIRECTLY answer the business question.
- Use ACTUAL column names from the query result.
- Write standard ANSI SQL compatible with DuckDB.
- If execute_query_tool returns an error, fix the SQL and retry once."""


def _inspect_gold_tables(gold_files: list[str]) -> dict:
    summary = {}
    for fp in gold_files:
        try:
            df = pd.read_parquet(fp)
            stem = Path(fp).stem.replace("-", "_").replace(" ", "_")
            summary[stem] = {
                "file": fp,
                "table_name": stem,
                "row_count": len(df),
                "columns": list(df.columns),
                "dtypes": {c: str(t) for c, t in df.dtypes.items()},
                "sample_rows": df.head(3).to_dict(orient="records"),
            }
        except Exception as e:
            summary[Path(fp).stem] = {"file": fp, "error": str(e)}
    return summary


def generate_chart_from_spec(df: pd.DataFrame, chart_spec: dict, chart_id: int) -> str:
    try:
        chart_type = chart_spec.get("type", "bar").lower()
        title = chart_spec.get("title", f"Chart {chart_id}")
        color = "#2ecc71"

        if chart_type == "bar":
            x_col = chart_spec.get("x_column")
            y_col = chart_spec.get("y_column")
            if x_col and y_col and y_col in df.columns and x_col in df.columns:
                agg_data = df.groupby(x_col)[y_col].sum().sort_values(ascending=False).head(15)
                fig = go.Figure(data=[go.Bar(x=agg_data.index, y=agg_data.values, marker_color=color)])
            elif x_col and x_col in df.columns:
                vc = df[x_col].value_counts().head(15)
                fig = go.Figure(data=[go.Bar(x=vc.index, y=vc.values, marker_color=color)])
            else:
                return ""
            fig.update_layout(title=title, xaxis_title=x_col, yaxis_title=y_col or "Count",
                              height=450, template="plotly_white")
            return fig.to_html(include_plotlyjs="cdn", div_id=f"chart_{chart_id}")

        elif chart_type == "line":
            x_col = chart_spec.get("x_column")
            y_col = chart_spec.get("y_column")
            if not (x_col and y_col and x_col in df.columns and y_col in df.columns):
                return ""
            fig = px.line(df, x=x_col, y=y_col, title=title, markers=True)
            fig.update_layout(height=450, template="plotly_white")
            return fig.to_html(include_plotlyjs="cdn", div_id=f"chart_{chart_id}")

        elif chart_type == "pie":
            labels_col = chart_spec.get("labels_column")
            values_col = chart_spec.get("values_column")
            if not (labels_col and values_col and labels_col in df.columns and values_col in df.columns):
                return ""
            agg_data = df.groupby(labels_col)[values_col].sum()
            fig = go.Figure(data=[go.Pie(labels=agg_data.index, values=agg_data.values,
                                         hole=0.35)])
            fig.update_layout(title=title, height=450)
            return fig.to_html(include_plotlyjs="cdn", div_id=f"chart_{chart_id}")

        elif chart_type == "scatter":
            x_col = chart_spec.get("x_column")
            y_col = chart_spec.get("y_column")
            if not (x_col and y_col and x_col in df.columns and y_col in df.columns):
                return ""
            fig = px.scatter(df, x=x_col, y=y_col, title=title)
            fig.update_layout(height=450, template="plotly_white")
            return fig.to_html(include_plotlyjs="cdn", div_id=f"chart_{chart_id}")

        return ""
    except Exception as e:
        _logger.warning(f"Chart {chart_id} generation error: {e}")
        return ""


def _extract_analysis(result: dict) -> dict:
    for msg in reversed(result.get("messages", [])):
        content = getattr(msg, "content", "")
        if not isinstance(content, str):
            continue
        text = content
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            continue
        try:
            parsed = json.loads(text[start: end + 1])
            if isinstance(parsed, dict) and "direct_answer" in parsed:
                return parsed
        except (json.JSONDecodeError, ValueError):
            continue
    return {}


def _make_reporter_tools(gold_files: list[str], run_id: str):
    conn = duckdb.connect(":memory:")
    scratchpad: dict = {}

    @tool
    def inspect_gold_tables_tool(confirmation: str = "execute") -> str:
        """Preview Gold financial Parquet tables before loading into DuckDB.

        Returns JSON summary: table name, row count, column names, dtypes, 3 sample rows.
        Call FIRST to understand what data is available.
        """
        return json.dumps(_inspect_gold_tables(gold_files), default=str)

    @tool
    def load_gold_data_tool(confirmation: str = "execute") -> str:
        """Load Gold Parquet files into DuckDB and return the full table catalog.

        Registers each Gold file as a DuckDB table. Returns column names, types,
        row counts, and sample data. Call before execute_query_tool.
        """
        catalog: dict = {}
        for fp in gold_files:
            df = pd.read_parquet(fp)
            stem = Path(fp).stem.replace("-", "_").replace(" ", "_")
            conn.register(stem, df)
            catalog[stem] = {
                "table_name": stem,
                "columns": list(df.columns),
                "dtypes": {c: str(t) for c, t in df.dtypes.items()},
                "sample": df.head(5).to_dict(orient="records"),
                "row_count": len(df),
            }
        scratchpad["catalog"] = catalog
        _logger.debug(f"[{run_id[:8]}] DuckDB: registered {list(catalog.keys())}")
        return json.dumps(catalog, default=str)

    @tool
    def execute_query_tool(sql_query: str) -> str:
        """Execute a SQL SELECT query against the loaded Gold tables in DuckDB.

        Call after load_gold_data_tool. Pass SQL as sql_query.
        Returns query result as JSON array (up to 100 rows).
        On error returns {"error": "..."} — fix SQL and retry once.
        """
        try:
            result_df = conn.execute(sql_query).fetchdf()
            scratchpad["result_df"] = result_df
            scratchpad["sql_query"] = sql_query
            _logger.debug(f"[{run_id[:8]}] Query returned {len(result_df)} rows")
            return json.dumps(result_df.head(100).to_dict(orient="records"), default=str)
        except Exception as e:
            _logger.warning(f"[{run_id[:8]}] Query error: {e} | SQL: {sql_query[:200]}")
            return json.dumps({"error": str(e)})

    return inspect_gold_tables_tool, load_gold_data_tool, execute_query_tool, scratchpad, conn


def _make_llm():
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(api_key=GOOGLE_API_KEY, model=GEMINI_MODEL)


def generate_report(
    gold_files: list[str],
    business_intent: str,
    run_id: str,
    task_description: str,
) -> str:
    """Reporter AI agent entry point.

    Returns:
        str: Path to the saved HTML report.
    """
    trace = AgentTrace("reporter", run_id)
    trace.set_input(gold_files=gold_files, business_intent=business_intent)

    _logger.info(f"[{run_id[:8]}] Reporter starting | intent: {business_intent[:80]}")
    audit = AuditLogger(run_id)
    audit.log("reporter", "started", gold_files=gold_files, intent=business_intent)

    if not gold_files:
        audit.log("reporter", "error", detail="No gold files provided", status="failed")
        trace.fail("No gold files provided")
        return ""

    inspect_tool, load_tool, query_tool, scratchpad, conn = _make_reporter_tools(gold_files, run_id)
    llm = _make_llm()

    _logger.info(f"[{run_id[:8]}] Reporter ReAct agent starting ({LLM_PROVIDER})")
    agent = create_agent(
        llm,
        [inspect_tool, load_tool, query_tool],
        system_prompt=REPORTER_AGENT_PROMPT,
    )

    try:
        result = agent.invoke({"messages": [HumanMessage(content=task_description)]})
    except Exception as e:
        trace.fail(str(e))
        conn.close()
        raise
    finally:
        conn.close()

    messages = result.get("messages", [])
    trace.extract_from_messages(messages)

    analysis_result = _extract_analysis(result)
    result_df: pd.DataFrame = scratchpad.get("result_df")  # type: ignore[assignment]
    query_code: str = scratchpad.get("sql_query", "-- No query executed")

    if result_df is None or result_df.empty:
        _logger.warning(f"[{run_id[:8]}] No query result — falling back to combined Gold data")
        fallback_dfs = [pd.read_parquet(fp) for fp in gold_files]
        result_df = pd.concat(fallback_dfs, ignore_index=True) if fallback_dfs else pd.DataFrame()
        query_code = "-- Fallback: combined all Gold tables"

    if not analysis_result:
        analysis_result = {
            "direct_answer": {
                "question": business_intent,
                "answer": "Analysis could not be structured.",
                "why": "Agent response did not contain a parseable JSON object.",
                "approach": "N/A",
            },
            "charts": [],
            "detailed_analysis": "No structured analysis available.",
        }

    _logger.info(f"[{run_id[:8]}] Query result: {result_df.shape[0]} rows x {result_df.shape[1]} cols")

    charts_html = []
    for idx, chart_spec in enumerate(analysis_result.get("charts", []), 1):
        chart_html = generate_chart_from_spec(result_df, chart_spec, idx)
        if chart_html:
            charts_html.append(chart_html)
    _logger.info(f"[{run_id[:8]}] Generated {len(charts_html)} charts")

    direct_answer = analysis_result.get("direct_answer", {})
    detailed_analysis = analysis_result.get("detailed_analysis", "No additional analysis provided.")

    query_code_escaped = query_code.replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    charts_section = "\n".join(charts_html) if charts_html else "<p>No charts generated.</p>"

    full_html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Financial Expense Report - {run_id[:8]}</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f0f4f8;
            color: #333;
        }}
        .header {{
            background: linear-gradient(135deg, #1a7a4a 0%, #2ecc71 100%);
            color: white;
            padding: 30px;
            border-radius: 12px;
            margin-bottom: 25px;
        }}
        .header h1 {{ margin: 0; font-size: 28px; }}
        .header p {{ margin: 8px 0 0 0; opacity: 0.92; font-size: 15px; }}
        .section {{
            background: white;
            padding: 25px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}
        .section h2 {{
            color: #1a7a4a;
            border-bottom: 3px solid #2ecc71;
            padding-bottom: 8px;
            margin-top: 0;
            font-size: 18px;
        }}
        .answer-box {{
            background: #eafaf1;
            padding: 18px;
            border-radius: 8px;
            border-left: 5px solid #2ecc71;
            font-size: 15px;
            line-height: 1.7;
            color: #1a3a2a;
        }}
        .approach-box {{ margin-top: 18px; }}
        .approach-box h3 {{ color: #1a7a4a; font-size: 15px; margin: 16px 0 8px 0; }}
        .code-block {{
            background: #f5f7fa;
            border: 1px solid #d1d9e0;
            border-radius: 6px;
            padding: 14px;
            overflow-x: auto;
            font-family: 'Courier New', monospace;
            font-size: 13px;
            line-height: 1.5;
            color: #333;
        }}
        .analysis-text {{ line-height: 1.75; color: #444; font-size: 14px; }}
        .chart-wrap {{ margin: 16px 0; }}
        .footer {{
            text-align: center;
            color: #aaa;
            margin-top: 36px;
            padding-top: 18px;
            border-top: 1px solid #e0e0e0;
            font-size: 13px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>&#128200; Financial Expense Report</h1>
        <p><strong>Business Question:</strong> {business_intent}</p>
        <p><strong>Run ID:</strong> {run_id[:8]}</p>
    </div>

    <div class="section">
        <h2>&#9989; Answer</h2>
        <div class="answer-box">{direct_answer.get('answer', 'No answer provided.')}</div>
        <div class="approach-box">
            <h3>Evidence</h3>
            <p class="analysis-text">{direct_answer.get('why', '')}</p>
            <h3>SQL Query Used</h3>
            <pre class="code-block">{query_code_escaped}</pre>
            <h3>Methodology</h3>
            <p class="analysis-text">{direct_answer.get('approach', '')}</p>
        </div>
    </div>

    <div class="section">
        <h2>&#128201; Visual Evidence</h2>
        <div class="chart-wrap">{charts_section}</div>
    </div>

    <div class="section">
        <h2>&#128269; Detailed Insights</h2>
        <p class="analysis-text">{detailed_analysis}</p>
    </div>

    <div class="footer">
        <p>Generated by <strong>Fin_Expenses</strong> — Financial Expense Analyzer Pipeline</p>
        <p>Report Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>
</body>
</html>"""

    report_path = str(REPORTS_DIR / f"report_{run_id[:8]}.html")
    _logger.info(f"[{run_id[:8]}] Saving HTML report → {report_path}")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(full_html)

    json_path = str(REPORTS_DIR / f"report_{run_id[:8]}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(analysis_result, f, indent=2)

    store_document(
        doc_id=f"report_{run_id}",
        text=json.dumps(analysis_result),
        metadata={"type": "expense_report", "run_id": run_id, "intent": business_intent},
    )

    audit.log("reporter", "completed", report_path=report_path, status="success")
    trace.set_output(report_path=report_path).complete()
    _logger.info(f"[{run_id[:8]}] Reporter done → {report_path}")
    return report_path
