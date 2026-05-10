from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from .llm import LocalLLMAdapter
from .storage import LocalStore
from .tools import QuerySafetyError, RobotLogTools


SYSTEM_PROMPT = """You are a local-only robot log analysis agent.
Return JSON only with this shape:
{"intent":"sql|compare_metric|search_events|clarify","sql":"...","metric_name":"...","group_by":"policy|robot|task","event_text":"...","answer_hint":"..."}
Use only known schema. Do not request files, network, or destructive actions."""


class RobotLogAgent:
    def __init__(self, store: LocalStore, llm: LocalLLMAdapter | None = None) -> None:
        self.store = store
        self.tools = RobotLogTools(store)
        self.llm = llm
        self.last_llm_response = None

    def ask(self, question: str) -> dict[str, Any]:
        plan_payload = self.create_plan(question)
        plan = plan_payload["plan"]
        result = self._execute_plan(plan)
        answer = synthesize_answer(question, plan, result)
        investigation_id = str(uuid.uuid4())
        self.store.upsert_many(
            "investigations",
            [
                {
                    "id": investigation_id,
                    "question": question,
                    "answer": answer,
                    "sql_used": result.get("sql", ""),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "model_runtime": self.llm.runtime if self.llm else "heuristic",
                    "model_name": self.llm.model if self.llm else "none",
                }
            ],
        )
        return {
            "id": investigation_id,
            "question": question,
            "answer": answer,
            "plan": plan,
            "sql": result.get("sql", ""),
            "rows": result.get("rows", []),
            "row_count": len(result.get("rows", [])),
            "chart": result.get("chart"),
            "error": result.get("error", ""),
            "planner": plan_payload["planner"],
        }

    def create_plan(self, question: str) -> dict[str, Any]:
        planner_mode = "heuristic"
        self.last_llm_response = None
        plan = self._plan_with_llm(question) if self.llm else None
        if plan:
            planner_mode = "llm"
        else:
            plan = heuristic_plan(question)
            if self.llm:
                planner_mode = "heuristic_fallback"
        plan = enrich_plan(plan)
        planner = self._planner_payload(planner_mode)
        diagram = build_plan_diagram(question, plan, planner)
        plan_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        self.store.upsert_many(
            "investigation_plans",
            [
                {
                    "id": plan_id,
                    "question": question,
                    "plan_json": json.dumps(plan),
                    "diagram_json": json.dumps(diagram),
                    "planner_json": json.dumps(planner),
                    "status": "pending",
                    "created_at": now,
                    "updated_at": now,
                }
            ],
        )
        return {
            "plan_id": plan_id,
            "question": question,
            "plan": plan,
            "diagram": diagram,
            "planner": planner,
            "status": "pending",
        }

    def run_plan(self, plan_id: str, edited_plan: dict[str, Any] | None = None) -> dict[str, Any]:
        record = self._load_plan_record(plan_id)
        if not record:
            return {"error": "Plan not found", "rows": [], "row_count": 0}
        if record.get("status") == "stopped":
            return {"error": "Plan was stopped and cannot be executed", "rows": [], "row_count": 0}
        question = record["question"]
        planner = json.loads(record["planner_json"])
        plan = normalize_plan(edited_plan) if edited_plan else json.loads(record["plan_json"])
        if not plan:
            return {"error": "Edited plan is invalid", "rows": [], "row_count": 0}
        plan = enrich_plan(plan)
        result = self._execute_plan(plan)
        answer = synthesize_answer(question, plan, result)
        now = datetime.now(timezone.utc).isoformat()
        self.store.upsert_many(
            "investigation_plans",
            [
                {
                    "id": plan_id,
                    "question": question,
                    "plan_json": json.dumps(plan),
                    "diagram_json": record["diagram_json"],
                    "planner_json": record["planner_json"],
                    "status": "executed",
                    "created_at": record["created_at"],
                    "updated_at": now,
                    "executed_at": now,
                    "answer": answer,
                    "sql_used": result.get("sql", ""),
                }
            ],
        )
        self.store.upsert_many(
            "investigations",
            [
                {
                    "id": str(uuid.uuid4()),
                    "question": question,
                    "answer": answer,
                    "sql_used": result.get("sql", ""),
                    "created_at": now,
                    "model_runtime": planner.get("runtime", "unknown"),
                    "model_name": planner.get("model", "unknown"),
                }
            ],
        )
        return {
            "plan_id": plan_id,
            "question": question,
            "answer": answer,
            "plan": plan,
            "planner": planner,
            "sql": result.get("sql", ""),
            "rows": result.get("rows", []),
            "row_count": len(result.get("rows", [])),
            "chart": result.get("chart"),
            "error": result.get("error", ""),
            "status": "executed",
        }

    def stop_plan(self, plan_id: str) -> dict[str, Any]:
        record = self._load_plan_record(plan_id)
        if not record:
            return {"error": "Plan not found"}
        now = datetime.now(timezone.utc).isoformat()
        self.store.upsert_many(
            "investigation_plans",
            [
                {
                    "id": plan_id,
                    "question": record["question"],
                    "plan_json": record["plan_json"],
                    "diagram_json": record["diagram_json"],
                    "planner_json": record["planner_json"],
                    "status": "stopped",
                    "created_at": record["created_at"],
                    "updated_at": now,
                }
            ],
        )
        return {"plan_id": plan_id, "status": "stopped"}

    def _load_plan_record(self, plan_id: str) -> dict[str, Any] | None:
        rows = self.store.query("SELECT * FROM investigation_plans WHERE id = ?", (plan_id,), limit=1)
        return rows[0] if rows else None

    def _plan_with_llm(self, question: str) -> dict[str, Any] | None:
        assert self.llm is not None
        schema = self.tools.list_schema()
        metrics = self.tools.get_metric_definitions()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": question,
                        "schema": schema,
                        "metrics": metrics,
                    }
                ),
            },
        ]
        response = self.llm.complete(messages)
        self.last_llm_response = response
        self.store.upsert_many(
            "model_runs",
            [
                {
                    "id": str(uuid.uuid4()),
                    "runtime": response.runtime,
                    "model": response.model,
                    "prompt_chars": sum(len(m["content"]) for m in messages),
                    "status": response.status,
                    "latency_ms": response.latency_ms,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "error": response.error,
                }
            ],
        )
        if response.status != "ok":
            return None
        try:
            return normalize_plan(json.loads(extract_json(response.text)))
        except json.JSONDecodeError:
            return None

    def _planner_payload(self, mode: str) -> dict[str, Any]:
        if not self.llm:
            return {
                "mode": mode,
                "runtime": "none",
                "model": "none",
                "status": "not_configured",
                "message": "No local LLM runtime is configured; built-in query rules were used.",
            }
        status = self.last_llm_response.status if self.last_llm_response else "not_called"
        error = self.last_llm_response.error if self.last_llm_response else ""
        if mode == "llm":
            message = "The local LLM generated the query/tool plan; SQL then fetched exact rows from the local index."
        elif mode == "heuristic_fallback":
            message = "The local LLM was unavailable or returned invalid JSON, so built-in fallback rules generated this query."
        else:
            message = "Built-in query rules generated this query."
        return {
            "mode": mode,
            "runtime": self.llm.runtime,
            "model": self.llm.model,
            "status": status,
            "error": error,
            "message": message,
        }

    def _execute_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        try:
            intent = plan.get("intent")
            if intent == "compare_metric":
                metric = plan.get("metric_name") or "grasp_success"
                group_by = plan.get("group_by") or "policy"
                result = self.tools.compare_metric(metric, group_by=group_by)
                return {
                    "sql": result.sql,
                    "rows": result.rows,
                    "chart": {"type": "bar", "x": "group_name", "y": "average_value"},
                }
            if intent == "search_events":
                result = self.tools.search_events(plan.get("event_text", ""), limit=100)
                return {"sql": result.sql, "rows": result.rows}
            if intent == "clarify":
                return {"sql": "", "rows": [], "error": plan.get("answer_hint", "Clarification needed")}
            sql = plan.get("sql") or heuristic_plan("").get("sql")
            result = self.tools.run_readonly_sql(sql, limit=200)
            return {"sql": result.sql, "rows": result.rows}
        except QuerySafetyError as exc:
            return {"sql": plan.get("sql", ""), "rows": [], "error": str(exc)}
        except Exception as exc:
            return {"sql": plan.get("sql", ""), "rows": [], "error": f"Query failed: {exc}"}


def extract_json(text: str) -> str:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def normalize_plan(plan: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(plan, dict):
        return None
    intent = str(plan.get("intent", "")).strip()
    if intent not in {"sql", "compare_metric", "search_events", "clarify"}:
        if plan.get("metric_name") and plan.get("group_by"):
            intent = "compare_metric"
        elif plan.get("event_text"):
            intent = "search_events"
        elif plan.get("sql"):
            intent = "sql"
        else:
            return None
    plan["intent"] = intent
    if intent == "compare_metric":
        group_by = str(plan.get("group_by") or "policy").lower()
        if "task" in group_by:
            group_by = "task"
        elif "robot" in group_by:
            group_by = "robot"
        else:
            group_by = "policy"
        plan["group_by"] = group_by
        plan["metric_name"] = str(plan.get("metric_name") or "grasp_success")
        plan.pop("sql", None)
    return plan


def enrich_plan(plan: dict[str, Any]) -> dict[str, Any]:
    plan = dict(plan)
    intent = plan.get("intent")
    if intent == "compare_metric":
        metric = plan.get("metric_name", "grasp_success")
        group_by = plan.get("group_by", "policy")
        plan.update(
            {
                "title": f"Compare {metric} by {group_by}",
                "query_type": "read_only_aggregation",
                "tables": ["metrics", "episodes", "policies", "robots"],
                "summary": f"Aggregate metric `{metric}` and group results by `{group_by}`.",
                "safety_checks": ["SELECT-only execution", "trusted metric tool", "table allowlist", "row limit"],
            }
        )
    elif intent == "search_events":
        plan.update(
            {
                "title": "Search robot events",
                "query_type": "read_only_event_search",
                "tables": ["events", "episodes"],
                "summary": f"Search local event messages for `{plan.get('event_text', '')}`.",
                "safety_checks": ["SELECT-only execution", "parameterized event search", "table allowlist", "row limit"],
            }
        )
    elif intent == "clarify":
        plan.update(
            {
                "title": "Clarify investigation request",
                "query_type": "clarification",
                "tables": [],
                "summary": plan.get("answer_hint", "Ask for clarification before querying."),
                "safety_checks": ["No query execution"],
            }
        )
    else:
        plan.update(
            {
                "title": "Run safe local SQL",
                "query_type": "read_only_sql",
                "tables": infer_tables(plan.get("sql", "")),
                "summary": plan.get("answer_hint", "Run a read-only local query and summarize matching rows."),
                "safety_checks": ["SELECT-only validation", "single-statement SQL", "table allowlist", "row limit"],
            }
        )
    return plan


def infer_tables(sql: str) -> list[str]:
    return sorted(set(re.findall(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][\w]*)", sql, flags=re.IGNORECASE)))


def build_plan_diagram(question: str, plan: dict[str, Any], planner: dict[str, Any]) -> dict[str, Any]:
    def node(
        node_id: str,
        label: str,
        detail: str,
        plan_items: list[str] | None = None,
        inputs: list[str] | None = None,
        outputs: list[str] | None = None,
        checks: list[str] | None = None,
        interrupt: str = "",
    ) -> dict[str, Any]:
        return {
            "id": node_id,
            "label": label,
            "detail": detail,
            "plan": plan_items or [],
            "inputs": inputs or [],
            "outputs": outputs or [],
            "checks": checks or [],
            "interrupt": interrupt,
        }

    intent = plan.get("intent", "sql")
    tables = [str(table) for table in plan.get("tables", [])]
    safety_checks = [str(check) for check in plan.get("safety_checks", [])]
    sql_preview, sql_params = preview_sql_for_plan(plan)
    tool_label = {
        "compare_metric": f"Compare `{plan.get('metric_name')}` by `{plan.get('group_by')}`",
        "search_events": f"Search events: `{plan.get('event_text', '')}`",
        "clarify": "Ask a clarification",
    }.get(intent, plan.get("query_type", "Safe local SQL"))
    tool_outputs = {
        "compare_metric": [
            f"Metric: {plan.get('metric_name', 'unknown')}",
            f"Group by: {plan.get('group_by', 'unknown')}",
            "Aggregation rows for chart + table",
        ],
        "search_events": [
            f"Event text: {plan.get('event_text', '') or 'any event text'}",
            "Matching event rows with episode ids",
        ],
        "clarify": ["Clarification prompt", "No database query"],
    }.get(
        intent,
        [
            "Validated SQL statement",
            f"Tables: {', '.join(tables) if tables else 'inferred at validation'}",
        ],
    )
    query_detail = "No query will run until approval."
    if intent == "compare_metric":
        query_detail = "Calls the trusted metric comparison tool, which emits read-only SQL internally."
    elif intent == "search_events":
        query_detail = "Runs a parameterized event search against the local index."
    elif intent == "sql":
        query_detail = "Runs the generated SELECT after SQL safety validation."
    elif intent == "clarify":
        query_detail = "Skips execution and asks a clarifying question."
    nodes = [
        node(
            "question",
            "User question",
            question,
            plan_items=question_plan_items(question, plan),
            outputs=["Natural language request", "Workspace-scoped local investigation"],
            interrupt="Edit the question and submit again before planning.",
        ),
        node(
            "planner",
            "LLM planner",
            f"{planner.get('runtime', 'unknown')} / {planner.get('model', 'unknown')} ({planner.get('status', 'unknown')})",
            plan_items=[
                f"Mapped the request to intent `{intent}`.",
                f"Selected query type `{plan.get('query_type', 'unknown')}`.",
                "Will use the local schema and metric catalog only; robot logs are not sent to a hosted model.",
            ],
            inputs=["Schema summary", "Metric definitions", "User question"],
            outputs=[
                f"Planner mode: {planner.get('mode', 'unknown')}",
                f"Intent: {intent}",
                f"Query type: {plan.get('query_type', 'unknown')}",
            ],
            checks=["Local runtime only", "No raw file access", "JSON plan required"],
            interrupt="Stop here if the planner chose the wrong intent.",
        ),
        node(
            "tool",
            "Tool plan",
            tool_label,
            plan_items=tool_plan_items(plan, sql_preview, sql_params),
            inputs=[f"Intent: {intent}", f"Tables: {', '.join(tables) if tables else 'none'}"],
            outputs=tool_outputs,
            checks=["Tool allowlist", "Parameters normalized"],
            interrupt="Edit the plan JSON if the metric, grouping, or SQL target is wrong.",
        ),
        node(
            "safety",
            "Safety checks",
            "Validate before any local execution.",
            plan_items=safety_plan_items(plan, sql_preview),
            inputs=["Generated plan", "Allowed tables and columns"],
            outputs=["Approved read-only operation", "Blocked error if unsafe"],
            checks=safety_checks + ["No network calls", "No destructive SQL"],
            interrupt="Stop if a check does not match what you expect.",
        ),
        node(
            "approval",
            "Approval gate",
            "Waiting for Run Plan or Stop.",
            plan_items=[
                "Review the metric, grouping, filters, tables, and SQL preview above.",
                "Run Plan executes the approved local query.",
                "Stop records the abandoned plan and does not run the answer query.",
            ],
            inputs=["Visible plan", "Editable JSON"],
            outputs=["Run command", "Stop record"],
            checks=["No SQL executed yet", "Audit trail kept locally"],
            interrupt="This is the main human checkpoint.",
        ),
        node(
            "query",
            "Local query",
            query_detail,
            plan_items=query_plan_items(plan, sql_preview, sql_params),
            inputs=["Approved plan", "DuckDB/SQLite local indexes"],
            outputs=["Rows", "SQL or tool trace", "Chart-ready values"],
            checks=["Row limit", "Timeout", "Read-only transaction"],
            interrupt="Future streaming mode can pause long scans here.",
        ),
        node(
            "answer",
            "Answer + evidence",
            "Summarize exact rows with cited local evidence.",
            plan_items=answer_plan_items(plan),
            inputs=["Query rows", "Episode ids", "Artifacts and source paths"],
            outputs=["Natural language answer", "Table", "Chart", "SQL preview", "Artifact links"],
            checks=["Evidence shown beside answer", "Runtime/model visible"],
            interrupt="Use the rows and SQL to challenge or refine the next question.",
        ),
    ]
    edges = [
        {"from": "question", "to": "planner"},
        {"from": "planner", "to": "tool"},
        {"from": "tool", "to": "safety"},
        {"from": "safety", "to": "approval"},
        {"from": "approval", "to": "query"},
        {"from": "query", "to": "answer"},
    ]
    return {"nodes": nodes, "edges": edges}


def preview_sql_for_plan(plan: dict[str, Any]) -> tuple[str, list[str]]:
    intent = plan.get("intent")
    if intent == "compare_metric":
        group_by = plan.get("group_by", "policy")
        group_expr = {
            "policy": "p.version",
            "robot": "r.name",
            "task": "e.task_name",
        }.get(group_by, "p.version")
        sql = f"""
        SELECT {group_expr} AS group_name,
               AVG(m.metric_value) AS average_value,
               COUNT(*) AS samples
        FROM metrics m
        JOIN episodes e ON e.id = m.episode_id
        LEFT JOIN policies p ON p.id = e.policy_id
        LEFT JOIN robots r ON r.id = e.robot_id
        WHERE m.metric_name = ?
        GROUP BY {group_expr}
        ORDER BY group_name
        LIMIT 100
        """
        return normalize_sql_preview(sql), [str(plan.get("metric_name", "grasp_success"))]
    if intent == "search_events":
        sql = """
        SELECT e.*, ep.task_name, ep.outcome
        FROM events e
        LEFT JOIN episodes ep ON ep.id = e.episode_id
        WHERE event_type LIKE ? OR message LIKE ?
        ORDER BY e.timestamp DESC
        LIMIT 100
        """
        text = str(plan.get("event_text", ""))
        return normalize_sql_preview(sql), [f"%{text}%", f"%{text}%"]
    if intent == "sql":
        return normalize_sql_preview(str(plan.get("sql", ""))), []
    return "", []


def normalize_sql_preview(sql: str) -> str:
    return "\n".join(line.rstrip() for line in sql.strip().splitlines())


def question_plan_items(question: str, plan: dict[str, Any]) -> list[str]:
    if plan.get("intent") == "compare_metric":
        metric = plan.get("metric_name", "grasp_success")
        group_by = plan.get("group_by", "policy")
        group_label = {"policy": "policy version", "robot": "robot name", "task": "task name"}.get(group_by, group_by)
        return [
            f"Interpret `{question}` as a metric comparison.",
            f"Measure `{metric}`.",
            f"Group the result by {group_label}.",
            "No time, robot, policy, or task filter was requested, so the plan uses all indexed episodes with that metric.",
        ]
    if plan.get("intent") == "search_events":
        return [
            f"Interpret `{question}` as an event search.",
            f"Search event_type and message for `{plan.get('event_text', '')}`.",
            "Return newest matching events with their episode context.",
        ]
    if plan.get("intent") == "clarify":
        return [
            "The request is not specific enough to query safely.",
            plan.get("answer_hint", "Ask a clarifying question before running a database query."),
        ]
    return [
        f"Interpret `{question}` as a read-only SQL investigation.",
        plan.get("answer_hint", "Return matching local records."),
    ]


def tool_plan_items(plan: dict[str, Any], sql_preview: str, sql_params: list[str]) -> list[str]:
    if plan.get("intent") == "compare_metric":
        return [
            "Tool call: `compare_metric(...)`.",
            f"`metric_name`: `{plan.get('metric_name', 'grasp_success')}`.",
            f"`group_by`: `{plan.get('group_by', 'policy')}`.",
            "Aggregation: `AVG(metric_value)` becomes the rate/score, and `COUNT(*)` becomes sample size.",
            f"SQL parameter values: {', '.join(f'`{param}`' for param in sql_params)}.",
        ]
    if plan.get("intent") == "search_events":
        return [
            "Tool call: `search_events(...)`.",
            f"`event_text`: `{plan.get('event_text', '')}`.",
            "Searches both event type and event message.",
            f"SQL parameter values: {', '.join(f'`{param}`' for param in sql_params)}.",
        ]
    if plan.get("intent") == "sql":
        tables = ", ".join(plan.get("tables", [])) or "none inferred"
        return [
            "Tool call: `run_readonly_duckdb/sqlite(...)`.",
            f"Referenced tables: {tables}.",
            "The SQL preview below is the statement that will be validated and executed.",
        ]
    return ["Tool call: none; ask for clarification first."]


def safety_plan_items(plan: dict[str, Any], sql_preview: str) -> list[str]:
    items = [
        f"Allowed tables for this plan: {', '.join(plan.get('tables', [])) or 'none'}.",
        "The final answer query must be a single SELECT statement.",
        "Blocked keywords include INSERT, UPDATE, DELETE, DROP, ALTER, ATTACH, and CREATE.",
    ]
    if "telemetry" in plan.get("tables", []):
        items.append("Telemetry access must include a WHERE clause so broad scans are rejected.")
    if sql_preview:
        items.append("SQL preview is validated again at execution time, after any user edits.")
    return items


def query_plan_items(plan: dict[str, Any], sql_preview: str, sql_params: list[str]) -> list[str]:
    if plan.get("intent") == "clarify":
        return ["No local query will run for this plan."]
    items = [
        "Execute only after Run Plan.",
        f"Read from: {', '.join(plan.get('tables', [])) or 'no tables'}.",
    ]
    if sql_params:
        items.append(f"Bind parameters: {', '.join(f'`{param}`' for param in sql_params)}.")
    if sql_preview:
        items.append(f"SQL preview:\n{sql_preview}")
    return items


def answer_plan_items(plan: dict[str, Any]) -> list[str]:
    if plan.get("intent") == "compare_metric":
        return [
            "Return one row per group with `group_name`, `average_value`, and `samples`.",
            "Render a bar chart using `group_name` on x and `average_value` on y.",
            "Summarize the highest/lowest groups and show the exact rows below the answer.",
        ]
    if plan.get("intent") == "search_events":
        return [
            "Return matching events with timestamp, severity, message, episode id, task, and outcome.",
            "Use episode ids as the drill-down path for timelines and artifacts.",
        ]
    if plan.get("intent") == "clarify":
        return ["Ask the user for the missing metric, filter, time window, or grouping."]
    return [
        "Return the matching rows from the local index.",
        "Show the SQL that produced the rows so the user can audit the result.",
    ]


def heuristic_plan(question: str) -> dict[str, Any]:
    q = question.lower()
    if "compare" in q:
        group_by = "task" if "task" in q else "robot" if "robot" in q else "policy"
        metric_name = "grasp_success"
        for candidate in (
            "execution_reward",
            "planning_reward",
            "reward",
            "failure_detected",
            "max_abs_force",
            "max_abs_torque",
            "mean_abs_force",
            "mean_abs_torque",
            "grasp_success",
        ):
            if candidate in q or candidate.replace("_", " ") in q:
                metric_name = candidate
                break
        if "failure" in q and metric_name == "grasp_success":
            metric_name = "failure_detected"
        return {"intent": "compare_metric", "metric_name": metric_name, "group_by": group_by}
    if "force" in q:
        return {
            "intent": "sql",
            "sql": """
            SELECT e.id, e.task_name, e.failure_reason, m.metric_value AS max_abs_force, e.source_path
            FROM metrics m
            JOIN episodes e ON e.id = m.episode_id
            WHERE m.metric_name = 'max_abs_force'
            ORDER BY m.metric_value DESC
            """,
            "answer_hint": "List episodes with highest force magnitude.",
        }
    if "failure" in q or "failed" in q or "why" in q:
        return {
            "intent": "sql",
            "sql": """
            SELECT failure_reason, COUNT(*) AS episodes
            FROM episodes
            WHERE outcome != 'success' OR failure_reason != ''
            GROUP BY failure_reason
            ORDER BY episodes DESC
            """,
            "answer_hint": "Summarize recurring failures.",
        }
    if "torque" in q or "limit" in q:
        return {
            "intent": "sql",
            "sql": """
            SELECT t.episode_id, e.task_name, p.version AS policy_version,
                   MAX(t.torque) AS max_torque, MAX(t.torque_limit) AS torque_limit,
                   MIN(t.timestamp) AS first_seen, e.source_path
            FROM telemetry t
            JOIN episodes e ON e.id = t.episode_id
            LEFT JOIN policies p ON p.id = e.policy_id
            WHERE t.torque_limit IS NOT NULL AND t.torque > t.torque_limit
            GROUP BY t.episode_id, e.task_name, p.version, e.source_path
            ORDER BY max_torque DESC
            """,
            "answer_hint": "List torque-limit violations.",
        }
    if "event" in q or "error" in q:
        return {"intent": "search_events", "event_text": "ERROR" if "error" in q else ""}
    return {
        "intent": "sql",
        "sql": """
        SELECT e.id, e.task_name, e.started_at, e.outcome, e.failure_reason,
               r.name AS robot, p.version AS policy_version
        FROM episodes e
        LEFT JOIN robots r ON r.id = e.robot_id
        LEFT JOIN policies p ON p.id = e.policy_id
        ORDER BY e.started_at DESC
        """,
        "answer_hint": "Show recent episodes.",
    }


def synthesize_answer(question: str, plan: dict[str, Any], result: dict[str, Any]) -> str:
    if result.get("error"):
        return result["error"]
    rows = result.get("rows", [])
    if not rows:
        return "I did not find matching local log records for that question."
    if plan.get("intent") == "compare_metric":
        parts = []
        for row in rows:
            value = row.get("average_value")
            if value is None:
                continue
            parts.append(f"{row.get('group_name')}: {value:.1%} across {row.get('samples')} samples")
        return "Metric comparison from local logs: " + "; ".join(parts) + "."
    if "torque" in question.lower() or "limit" in question.lower():
        top = rows[0]
        return (
            f"Found {len(rows)} episode(s) with torque above limit. "
            f"Highest was {top.get('max_torque')} vs limit {top.get('torque_limit')} "
            f"in episode {top.get('episode_id')}."
        )
    if "failure" in question.lower() or "failed" in question.lower():
        parts = [f"{row.get('failure_reason') or 'unspecified'}: {row.get('episodes')}" for row in rows[:5]]
        return "Recurring failure reasons: " + "; ".join(parts) + "."
    return f"Found {len(rows)} matching local record(s)."
