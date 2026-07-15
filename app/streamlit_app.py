"""Fin_Expenses — Financial Expense Analyzer Streamlit UI.

Guides users through the full pipeline in five phases:
1) Upload expense CSV(s) + business question
2) Review/approve Bronze STTM (ingestion rules)
3) Review/approve Silver STTM (cleansing rules)
4) Review/approve Gold STTM (aggregation rules)
5) View and download the financial report
"""

import sys
import json
import html
from textwrap import dedent
from pathlib import Path

# Ensure project root is on the Python path regardless of where streamlit is launched
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
from core.config import LANDING_DIR, STTM_DIR
from core.audit import AuditLogger
from agents.orchestrator import (
    run_until_bronze_sttm,
    run_bronze_to_silver_sttm,
    run_silver_to_gold_sttm,
    run_gold_and_report,
)

st.set_page_config(
    page_title="Fin_Expenses — Financial Expense Analyzer",
    page_icon="💰",
    layout="wide",
)

PROGRESS_STEPS = [
    ("upload",      "Upload & Intent"),
    ("bronze_sttm", "Bronze STTM Review"),
    ("bronze_load", "Bronze Ingestion"),
    ("silver_sttm", "Silver STTM Review"),
    ("silver_load", "Silver Cleansing"),
    ("gold_sttm",   "Gold STTM Review"),
    ("gold_load",   "Gold Materialise"),
    ("report",      "Expense Report"),
]

SELECTION_COL = "_selected_for_approval"


# ---------------------------------------------------------------------------
# Progress banner
# ---------------------------------------------------------------------------

def render_progress_banner(current_phase: str, state: dict | None = None,
                            report_complete: bool = False) -> None:
    phase_to_index = {phase: idx for idx, (phase, _) in enumerate(PROGRESS_STEPS)}
    current_index = phase_to_index.get(current_phase, 0)

    report_path = (state or {}).get("report_path", "")
    report_exists = bool(report_path) and Path(str(report_path)).exists()
    if current_phase == "report" and (report_complete or report_exists):
        current_index += 1

    banner_parts = [
        "<style>"
        ".fe-progress-shell{position:sticky;top:0;z-index:1000;padding:0.35rem 0 1rem 0;"
        "background:linear-gradient(180deg,rgba(14,17,23,0.96) 0%,rgba(14,17,23,0.88) 85%,rgba(14,17,23,0) 100%);"
        "backdrop-filter:blur(10px);}"
        ".fe-progress{display:flex;align-items:flex-start;justify-content:center;gap:0;width:100%;"
        "padding:1rem 1.25rem 0.25rem 1.25rem;border:1px solid rgba(46,204,113,0.24);border-radius:18px;"
        "background:linear-gradient(135deg,rgba(24,40,31,0.96) 0%,rgba(18,33,23,0.92) 100%);"
        "box-shadow:0 18px 40px rgba(0,0,0,0.28);}"
        ".fe-progress-step{flex:1 1 0;min-width:0;display:flex;flex-direction:column;"
        "align-items:center;text-align:center;position:relative;}"
        ".fe-progress-step:not(:last-child)::after{content:'';position:absolute;top:1.1rem;"
        "left:calc(50% + 1.35rem);width:calc(100% - 2.7rem);height:4px;border-radius:999px;"
        "background:rgba(91,122,103,0.45);}"
        ".fe-progress-step.is-complete:not(:last-child)::after{background:linear-gradient(90deg,#1a7a4a 0%,#2ecc71 100%);}"
        ".fe-progress-step.is-current:not(:last-child)::after{background:linear-gradient(90deg,#f0b84b 0%,rgba(91,122,103,0.45) 100%);}"
        ".fe-progress-node{width:2.7rem;height:2.7rem;border-radius:999px;display:flex;"
        "align-items:center;justify-content:center;font-size:1rem;font-weight:700;"
        "border:3px solid rgba(46,204,113,0.35);background:#18281c;color:#d6eedd;position:relative;z-index:1;box-sizing:border-box;}"
        ".fe-progress-step.is-complete .fe-progress-node{background:linear-gradient(135deg,#159a5d 0%,#2ecc71 100%);"
        "border-color:rgba(46,204,113,0.5);color:#fff;box-shadow:0 0 0 8px rgba(46,204,113,0.12);}"
        ".fe-progress-step.is-current .fe-progress-node{background:linear-gradient(135deg,#f3b63e 0%,#ffcf70 100%);"
        "border-color:rgba(255,216,140,0.7);color:#1b1f27;box-shadow:0 0 0 8px rgba(243,182,62,0.16);}"
        ".fe-progress-label{margin-top:0.75rem;font-size:0.88rem;line-height:1.25;color:#b8d4c0;"
        "font-weight:600;max-width:9rem;}"
        ".fe-progress-step.is-current .fe-progress-label{color:#fff2c6;}"
        ".fe-progress-step.is-complete .fe-progress-label{color:#c8f0d8;}"
        "@media(max-width:900px){.fe-progress{overflow-x:auto;justify-content:flex-start;}"
        ".fe-progress-step{min-width:140px;}}"
        "</style>"
        "<div class='fe-progress-shell'><div class='fe-progress'>"
    ]

    for idx, (_, label) in enumerate(PROGRESS_STEPS):
        if idx < current_index:
            cls, marker = "is-complete", "✓"
        elif idx == current_index:
            cls, marker = "is-current", str(idx + 1)
        else:
            cls, marker = "is-pending", str(idx + 1)
        banner_parts.append(
            f"<div class='fe-progress-step {cls}'>"
            f"<div class='fe-progress-node'>{marker}</div>"
            f"<div class='fe-progress-label'>{label}</div></div>"
        )

    banner_parts.append("</div></div>")
    st.markdown("".join(banner_parts), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Audit trail panel
# ---------------------------------------------------------------------------

def _current_audit_logs() -> list[dict]:
    run_id = st.session_state.get("current_run_id", "")
    if not run_id:
        return []
    return AuditLogger(run_id).get_logs()


def _status_class(entry: dict) -> str:
    status = str(entry.get("status", "")).strip().lower()
    action = str(entry.get("action", "")).strip().lower()
    if status in {"failed", "error"} or "failed" in action or "error" in action:
        return "is-failed"
    if status in {"success", "completed"}:
        return "is-success"
    if status in {"in_progress", "started", "running"}:
        return "is-progress"
    return "is-neutral"


def _render_audit_card(entry: dict, latest: bool = False) -> str:
    timestamp = str(entry.get("timestamp", ""))
    time_text = timestamp[11:19] if len(timestamp) >= 19 else "--:--:--"
    agent = html.escape(str(entry.get("agent", "unknown")))
    action = html.escape(str(entry.get("action", "")))
    rationale = html.escape(str(
        entry.get("rationale") or entry.get("detail") or "No rationale captured"
    ))
    phase = html.escape(str(entry.get("phase", "-") or "-"))
    status = html.escape(str(entry.get("status", "-") or "-"))
    card_class = _status_class(entry)
    badge = "<span class='fe-audit-latest'>LATEST</span>" if latest else ""

    return (
        f"<div class='fe-audit-card {card_class}'>"
        f"<div class='fe-audit-top'><span class='fe-audit-time'>{time_text}</span>{badge}</div>"
        f"<div class='fe-audit-head'>{agent} <span class='fe-audit-sep'>|</span> {action}</div>"
        f"<div class='fe-audit-reason'>{rationale}</div>"
        f"<div class='fe-audit-meta'><span>Phase: {phase}</span>"
        f"<span class='fe-audit-status'>{status}</span></div>"
        "</div>"
    )


def render_audit_trail_panel() -> None:
    st.markdown("### Audit Trail")
    st.caption("Current run events")

    logs = _current_audit_logs()
    if not logs:
        st.info("No audit events yet. Start the pipeline to see agent decisions here.")
        return

    latest_event = logs[-1]
    previous_events = list(reversed(logs[:-1]))

    style_block = dedent("""
    <style>
    .fe-audit-wrap { width: 100%; }
    .fe-audit-card {
        border: 1px solid rgba(46,204,113,0.2);
        border-left-width: 5px;
        border-radius: 10px;
        padding: 0.5rem 0.6rem;
        margin-bottom: 0.45rem;
        background: linear-gradient(135deg, rgba(20,35,25,0.94) 0%, rgba(14,24,18,0.92) 100%);
        box-shadow: 0 6px 16px rgba(0,0,0,0.18);
    }
    .fe-audit-card.is-success { border-left-color: #2ecc71; }
    .fe-audit-card.is-progress { border-left-color: #f3b63e; }
    .fe-audit-card.is-failed  { border-left-color: #e74c3c; }
    .fe-audit-card.is-neutral { border-left-color: #7fb897; }
    .fe-audit-top { display:flex; justify-content:space-between; align-items:center;
        margin-bottom:0.18rem; color:#7fb897; font-size:0.72rem; font-weight:700; }
    .fe-audit-latest { background:linear-gradient(135deg,#f3b63e,#ffd27c);
        color:#1b1f27; border-radius:999px; padding:0.08rem 0.35rem;
        font-size:0.62rem; font-weight:800; }
    .fe-audit-head { color:#d0eed8; font-size:0.82rem; font-weight:700;
        line-height:1.22; margin-bottom:0.2rem; word-break:break-word; }
    .fe-audit-sep { color:#7fb897; }
    .fe-audit-reason { color:#a8ccb4; font-size:0.76rem; line-height:1.18;
        margin-bottom:0.22rem; display:-webkit-box; -webkit-line-clamp:3;
        -webkit-box-orient:vertical; overflow:hidden; word-break:break-word; }
    .fe-audit-meta { display:flex; justify-content:space-between;
        color:#7fb897; font-size:0.7rem; }
    .fe-audit-status { text-transform:uppercase; letter-spacing:0.03em; font-weight:700; }
    .fe-audit-history { max-height:450px; overflow-y:auto;
        padding-right:0.1rem; margin-top:0.35rem; }
    .fe-audit-history-empty { color:#7fb897; font-size:0.76rem; padding:0.3rem 0.1rem; }
    </style>
    """)

    previous_cards = "".join(_render_audit_card(e) for e in previous_events)
    if not previous_cards:
        previous_cards = "<div class='fe-audit-history-empty'>No previous events for this run.</div>"

    panel_html = (
        style_block
        + "<div class='fe-audit-wrap'>"
        + _render_audit_card(latest_event, latest=True)
        + f"<div class='fe-audit-history'>{previous_cards}</div>"
        + "</div>"
    )
    st.markdown(panel_html, unsafe_allow_html=True)

    run_id = st.session_state.get("current_run_id", "current")
    st.download_button(
        "Download Audit Trail",
        data=json.dumps(logs, indent=2),
        file_name=f"audit_{run_id}.json",
        mime="application/json",
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# STTM editor helpers
# ---------------------------------------------------------------------------

def _prepare_sttm_editor_df(df: pd.DataFrame) -> pd.DataFrame:
    editor_df = df.copy()
    if SELECTION_COL not in editor_df.columns:
        editor_df.insert(0, SELECTION_COL, True)
    editor_df[SELECTION_COL] = editor_df[SELECTION_COL].fillna(True).astype(bool)
    return editor_df


def _extract_selected_rows(edited_df: pd.DataFrame) -> pd.DataFrame:
    if SELECTION_COL not in edited_df.columns:
        return edited_df.copy()
    return edited_df[edited_df[SELECTION_COL]].drop(columns=[SELECTION_COL], errors="ignore")


def _reset_session() -> None:
    st.session_state.phase = "upload"
    st.session_state.pipeline_state = None
    st.session_state.current_run_id = ""
    st.session_state.report_complete = False


# ---------------------------------------------------------------------------
# App header
# ---------------------------------------------------------------------------

st.title("💰 Fin_Expenses — Financial Expense Analyzer")
st.markdown(
    "Upload your expense or transaction CSV files and ask a financial question. "
    "The multi-agent pipeline processes data through **Bronze → Silver → Gold** layers "
    "with human approval at each stage, then generates an HTML expense report with charts."
)

# Session state init
for key, default in [
    ("pipeline_state", None),
    ("phase", "upload"),
    ("current_run_id", ""),
    ("report_complete", False),
]:
    if key not in st.session_state:
        st.session_state[key] = default

if st.session_state.pipeline_state and st.session_state.pipeline_state.get("run_id"):
    st.session_state.current_run_id = st.session_state.pipeline_state["run_id"]

render_progress_banner(
    st.session_state.phase,
    st.session_state.pipeline_state,
    st.session_state.get("report_complete", False),
)

main_col, audit_col = st.columns([3.4, 1.4], gap="large")

with audit_col:
    render_audit_trail_panel()

with main_col:

    # ===== PHASE 1: UPLOAD =====
    if st.session_state.phase == "upload":
        st.header("📤 Phase 1: Upload Expense Data & Define Question")
        st.markdown(
            "**Supported files**: transaction exports, expense sheets, budget CSVs. "
            "Upload one or more CSV files to analyse together."
        )

        uploaded_files = st.file_uploader(
            "Upload CSV files (transactions, expenses, budgets)",
            type=["csv"],
            accept_multiple_files=True,
            help="You can upload the sample_data/transactions.csv included in this project to try it out.",
        )

        business_intent = st.text_area(
            "Your Financial Question",
            placeholder=(
                "Examples:\n"
                "• Which expense categories are consuming the most budget?\n"
                "• What is my monthly spending trend over the last 6 months?\n"
                "• Which months had the highest total expenses?\n"
                "• Show me a breakdown of spending by category."
            ),
            height=120,
        )

        if st.button("🚀 Start Analysis", disabled=not (uploaded_files and business_intent),
                     type="primary", use_container_width=True):
            saved_paths = []
            for uf in uploaded_files:
                if uf is None:
                    st.error("One of the uploaded files is invalid.")
                    st.stop()
                save_path = str(LANDING_DIR / uf.name)
                try:
                    with open(save_path, "wb") as f:
                        f.write(uf.getbuffer())
                    saved_paths.append(save_path)
                except Exception as e:
                    st.error(f"Failed to save {uf.name}: {e}")
                    st.stop()

            with st.spinner("🔍 Profiling financial data and generating Bronze STTM..."):
                try:
                    result = run_until_bronze_sttm(saved_paths, business_intent)
                    st.session_state.pipeline_state = result
                    st.session_state.current_run_id = result.get("run_id", "")
                    if result.get("error"):
                        st.error(f"Pipeline error: {result['error']}")
                    else:
                        st.session_state.phase = "bronze_sttm"
                        st.rerun()
                except Exception as e:
                    import traceback
                    st.error(f"Pipeline failed: {e}")
                    st.code(traceback.format_exc())


    # ===== PHASE 2: BRONZE STTM =====
    elif st.session_state.phase == "bronze_sttm":
        st.header("🥉 Phase 2: Review Bronze Layer STTM")
        state = st.session_state.pipeline_state
        st.info(
            "**Bronze Layer** — Raw ingestion rules: column renames, type casts "
            "(amounts→float, dates→date), metadata injection. Review and uncheck any rules to exclude."
        )

        sttm_path = state.get("sttm_bronze_path", "")
        if sttm_path and Path(sttm_path).exists():
            df = pd.read_csv(sttm_path)
            editor_df = _prepare_sttm_editor_df(df)
            st.write(f"**Total transformation rules:** {len(df)}")

            edited_df = st.data_editor(
                editor_df,
                use_container_width=True,
                num_rows="fixed",
                hide_index=True,
                column_config={
                    SELECTION_COL: st.column_config.CheckboxColumn("Approve", default=True),
                    "transformation_logic": st.column_config.TextColumn(
                        "Transformation Logic", width="large"
                    ),
                },
                key="bronze_sttm_editor",
                height=480,
            )

            selected_df = _extract_selected_rows(edited_df)
            if selected_df.empty:
                st.warning("Select at least one rule to continue.")

            if st.button("✅ Approve & Run Bronze Ingestion", type="primary",
                         use_container_width=True, disabled=selected_df.empty):
                selected_df.to_csv(sttm_path, index=False)
                with st.spinner("⚙️ Executing Bronze ingestion and generating Silver STTM..."):
                    result = run_bronze_to_silver_sttm(state)
                    st.session_state.pipeline_state = result
                    st.session_state.current_run_id = result.get("run_id", st.session_state.current_run_id)
                    if result.get("error"):
                        st.error(f"Pipeline error: {result['error']}")
                    else:
                        st.session_state.phase = "silver_sttm"
                        st.rerun()
        else:
            st.error("Bronze STTM file not found. Please restart the pipeline.")


    # ===== PHASE 3: SILVER STTM =====
    elif st.session_state.phase == "silver_sttm":
        st.header("🥈 Phase 3: Review Silver Layer STTM")
        state = st.session_state.pipeline_state
        st.info(
            "**Silver Layer** — Data cleansing rules: null handling (fill amount nulls with 0, "
            "drop date nulls), deduplication, YYYY-MM-DD date standardisation, "
            "category title-casing. Review and adjust."
        )

        sttm_path = state.get("sttm_silver_path", "")
        if sttm_path and Path(sttm_path).exists():
            df = pd.read_csv(sttm_path)
            editor_df = _prepare_sttm_editor_df(df)
            st.write(f"**Total transformation rules:** {len(df)}")

            edited_df = st.data_editor(
                editor_df,
                use_container_width=True,
                num_rows="fixed",
                hide_index=True,
                column_config={
                    SELECTION_COL: st.column_config.CheckboxColumn("Approve", default=True),
                    "transformation_logic": st.column_config.TextColumn(
                        "Transformation Logic", width="large"
                    ),
                },
                key="silver_sttm_editor",
                height=480,
            )

            selected_df = _extract_selected_rows(edited_df)
            if selected_df.empty:
                st.warning("Select at least one rule to continue.")

            if st.button("✅ Approve & Run Silver Cleansing", type="primary",
                         use_container_width=True, disabled=selected_df.empty):
                selected_df.to_csv(sttm_path, index=False)
                with st.spinner("⚙️ Executing Silver cleansing and generating Gold STTM..."):
                    result = run_silver_to_gold_sttm(state)
                    st.session_state.pipeline_state = result
                    st.session_state.current_run_id = result.get("run_id", st.session_state.current_run_id)
                    if result.get("error"):
                        st.error(f"Pipeline error: {result['error']}")
                    else:
                        st.session_state.phase = "gold_sttm"
                        st.rerun()
        else:
            st.error("Silver STTM file not found. Please restart the pipeline.")


    # ===== PHASE 4: GOLD STTM =====
    elif st.session_state.phase == "gold_sttm":
        st.header("🥇 Phase 4: Review Gold Layer STTM")
        state = st.session_state.pipeline_state
        st.info(
            "**Gold Layer** — Analytics materialisation rules: category-level expense totals, "
            "monthly trend tables, joins across expense datasets. These rules shape the data "
            "your business question will be answered from."
        )

        sttm_path = state.get("sttm_gold_path", "")
        if sttm_path and Path(sttm_path).exists():
            df = pd.read_csv(sttm_path)
            editor_df = _prepare_sttm_editor_df(df)
            st.write(f"**Total transformation rules:** {len(df)}")

            edited_df = st.data_editor(
                editor_df,
                use_container_width=True,
                num_rows="fixed",
                hide_index=True,
                column_config={
                    SELECTION_COL: st.column_config.CheckboxColumn("Approve", default=True),
                    "transformation_logic": st.column_config.TextColumn(
                        "Transformation Logic", width="large"
                    ),
                },
                key="gold_sttm_editor",
                height=480,
            )

            selected_df = _extract_selected_rows(edited_df)
            if selected_df.empty:
                st.warning("Select at least one rule to continue.")

            if st.button("✅ Approve & Generate Report", type="primary",
                         use_container_width=True, disabled=selected_df.empty):
                selected_df.to_csv(sttm_path, index=False)
                with st.spinner("⚙️ Executing Gold materialisation and generating expense report..."):
                    result = run_gold_and_report(state)
                    st.session_state.pipeline_state = result
                    st.session_state.current_run_id = result.get("run_id", st.session_state.current_run_id)
                    if result.get("error"):
                        st.error(f"Pipeline error: {result['error']}")
                    else:
                        st.session_state.phase = "report"
                        st.rerun()
        else:
            st.error("Gold STTM file not found. Please restart the pipeline.")


    # ===== PHASE 5: REPORT =====
    elif st.session_state.phase == "report":
        st.header("📊 Phase 5: Financial Expense Report")
        state = st.session_state.pipeline_state
        st.session_state.report_complete = True

        report_path = state.get("report_path", "")
        if report_path and Path(report_path).exists():
            with open(report_path, "r", encoding="utf-8") as f:
                report_html = f.read()

            st.components.v1.html(report_html, height=2200, scrolling=True)

            col1, col2 = st.columns(2)
            with col1:
                with open(report_path, "rb") as f:
                    st.download_button(
                        label="📥 Download HTML Report",
                        data=f.read(),
                        file_name="expense_report.html",
                        mime="text/html",
                        use_container_width=True,
                    )
            with col2:
                if st.button("🔄 Start New Analysis", use_container_width=True):
                    _reset_session()
                    st.rerun()
        else:
            st.error("Report file not found. Check the pipeline execution logs.")
            if st.button("🔄 Start New Analysis"):
                _reset_session()
                st.rerun()
