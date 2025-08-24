import os
import asyncio
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel
from dotenv import load_dotenv

# --- OpenAI Agents SDK ---
from agents import Agent, Runner, set_default_openai_key
# (SDK docs / quickstart show Agent + Runner orchestration)

load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
JIRA_BASE_URL = os.environ.get("JIRA_BASE_URL", "").rstrip("/")
JIRA_EMAIL = os.environ.get("JIRA_EMAIL")
JIRA_API_TOKEN = os.environ.get("JIRA_API_TOKEN")  # token for Cloud; password if Server/DC


# ---------- Models for structured output ----------

class JiraSummary(BaseModel):
    title: str
    one_line: str
    status: str
    key: str
    priority: Optional[str] = None
    reporter: Optional[str] = None
    assignee: Optional[str] = None
    key_points: List[str]
    next_actions: List[str]
    risks: List[str]
    # NEW: ask the agent to propose one RCA label to apply (fallback to 'rca-needed')
    rca_label: Optional[str] = None


# ---------- Jira helpers ----------

def _jira_auth_headers() -> Dict[str, str]:
    import base64

    if not (JIRA_EMAIL and JIRA_API_TOKEN):
        raise RuntimeError("Missing JIRA_EMAIL or JIRA_API_TOKEN")
    token = base64.b64encode(f"{JIRA_EMAIL}:{JIRA_API_TOKEN}".encode()).decode()
    return {"Authorization": f"Basic {token}", "Accept": "application/json"}

async def fetch_issue(issue_key: str) -> Dict[str, Any]:
    """
    Fetch a Jira issue (fields + comments).
    Works for Jira Cloud (REST v3) and most Server/DC (REST v2/v3).
    """
    if not JIRA_BASE_URL:
        raise RuntimeError("Missing JIRA_BASE_URL")

    fields = [
        "summary", "description", "status", "priority", "labels",
        "reporter", "assignee", "created", "updated", "issuetype",
    ]
    params = {"fields": ",".join(fields)}
    headers = _jira_auth_headers()

    async with httpx.AsyncClient(timeout=30.0) as client:
        # Issue details
        issue_url = f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}"
        r = await client.get(issue_url, params=params, headers=headers)
        r.raise_for_status()
        issue = r.json()

        # Comments (separate endpoint keeps response lean)
        comments_url = f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}/comment"
        rc = await client.get(comments_url, headers=headers, params={"maxResults": 100})
        rc.raise_for_status()
        comments = rc.json().get("comments", [])

    issue["__comments"] = comments
    return issue


# ---------- OpenAI Agent ----------

def make_summarizer_agent() -> Agent:
    """
    Creates a single-agent workflow using the Agents SDK.
    The default model provider under the hood is OpenAI Responses API.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError("Missing OPENAI_API_KEY")
    set_default_openai_key(OPENAI_API_KEY)

    instructions = (
        "You are a senior engineering triage assistant. Summarize a Jira issue for a busy reader.\n"
        "Input will contain JSON for fields and recent comments. Produce concise, actionable output.\n"
        "Rules:\n"
        "• Prefer facts in the ticket over speculation.\n"
        "• Turn long descriptions and comment threads into bullet key points.\n"
        "• Extract concrete next actions (owners, blockers, due dates if present).\n"
        "• Note explicit risks or unknowns.\n"
        "• Keep it professional; avoid repeating boilerplate.\n"
        "\n"
        "Also propose exactly ONE root-cause-analysis label for the issue in the field 'rca_label'. "
        "Choose from this set: ['rca-needed','rca-code','rca-config','rca-infra','rca-network',"
        "'rca-dependency','rca-data','rca-ops','rca-third-party','rca-unknown'].\n"
        "If you are unsure, use 'rca-needed'."
    )

    return Agent(
        name="Jira Summarizer",
        instructions=instructions,
        output_type=JiraSummary,  # ensures a structured response
    )


def _pluck_safe_text(adf_or_text: Any) -> str:
    """
    Jira Cloud uses Atlassian Document Format (ADF) for rich text fields.
    This helper extracts a plain-ish string when possible; otherwise falls back to str().
    """
    try:
        # Simple ADF walker (depth-first) to gather 'text' nodes
        texts: List[str] = []
        def walk(node: Any):
            if isinstance(node, dict):
                if "text" in node and isinstance(node["text"], str):
                    texts.append(node["text"])
                for k, v in node.items():
                    if isinstance(v, (dict, list)):
                        walk(v)
            elif isinstance(node, list):
                for x in node:
                    walk(x)
        if isinstance(adf_or_text, dict) and adf_or_text.get("type") == "doc":
            walk(adf_or_text)
            return " ".join(texts).strip()
        if isinstance(adf_or_text, str):
            return adf_or_text.strip()
        return str(adf_or_text)
    except Exception:
        return str(adf_or_text)


def shape_issue_for_llm(issue: Dict[str, Any]) -> Dict[str, Any]:
    f = issue.get("fields", {})
    desc = _pluck_safe_text(f.get("description"))
    comments = issue.get("__comments", [])
    comment_blurbs = [
        {
            "author": (c.get("author") or {}).get("displayName"),
            "created": c.get("created"),
            "body": _pluck_safe_text(c.get("body")),
        }
        for c in comments
    ]

    return {
        "key": issue.get("key"),
        "summary": f.get("summary"),
        "status": (f.get("status") or {}).get("name"),
        "priority": (f.get("priority") or {}).get("name"),
        "reporter": (f.get("reporter") or {}).get("displayName"),
        "assignee": (f.get("assignee") or {}).get("displayName"),
        "labels": f.get("labels") or [],
        "description_text": desc,
        "comments": comment_blurbs,
        "created": f.get("created"),
        "updated": f.get("updated"),
        "issuetype": (f.get("issuetype") or {}).get("name"),
    }


# ---------- NEW: Jira write helpers (comment + labels) ----------

def _adf_text_para(text: str) -> Dict[str, Any]:
    return {"type": "paragraph", "content": [{"type": "text", "text": text}]}

def _adf_heading(text: str, level: int = 3) -> Dict[str, Any]:
    return {"type": "heading", "attrs": {"level": level}, "content": [{"type": "text", "text": text}]}

def _adf_bullets(items: List[str]) -> Dict[str, Any]:
    if not items:
        items = ["-"]
    return {
        "type": "bulletList",
        "content": [
            {"type": "listItem", "content": [{"type": "paragraph", "content": [{"type": "text", "text": it}]}]}
            for it in items
        ],
    }

def build_adf_comment(summary: JiraSummary, issue_url: str) -> Dict[str, Any]:
    """Builds a rich ADF comment with sections for key points, next actions, and risks."""
    return {
        "type": "doc",
        "version": 1,
        "content": [
            _adf_heading(f"🤖 AI Summary — {summary.key}: {summary.title}", level=2),
            _adf_text_para(f"Status: {summary.status} | Priority: {summary.priority or '-'}"),
            _adf_text_para(f"Assignee: {summary.assignee or '-'} | Reporter: {summary.reporter or '-'}"),
            _adf_text_para(f"One-liner: {summary.one_line}"),
            _adf_heading("Key points"),
            _adf_bullets(summary.key_points),
            _adf_heading("Next actions"),
            _adf_bullets(summary.next_actions),
            _adf_heading("Risks"),
            _adf_bullets(summary.risks),
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Open in Jira: "},
                    {"type": "text", "text": issue_url, "marks": [{"type": "link", "attrs": {"href": issue_url}}]},
                ],
            },
        ],
    }

async def post_jira_comment(issue_key: str, adf_doc: Dict[str, Any]) -> None:
    """Create a Jira Cloud comment (ADF body) on the issue."""
    if not JIRA_BASE_URL:
        raise RuntimeError("Missing JIRA_BASE_URL")
    url = f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}/comment"
    headers = _jira_auth_headers() | {"Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.post(url, headers=headers, json={"body": adf_doc})
        r.raise_for_status()

async def add_issue_labels(issue_key: str, labels_to_add: List[str]) -> None:
    """Adds labels to an issue without clobbering existing ones."""
    labels_to_add = [lbl for lbl in (labels_to_add or []) if lbl]
    if not labels_to_add:
        return
    url = f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}"
    headers = _jira_auth_headers() | {"Content-Type": "application/json"}
    payload = {
        "update": {
            "labels": [{"add": lbl} for lbl in labels_to_add]
        }
    }
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.put(url, headers=headers, json=payload)
        r.raise_for_status()


# ---------- Summarize + write-back flow ----------

async def summarize_issue(issue_key: str) -> JiraSummary:
    agent = make_summarizer_agent()
    raw_issue = await fetch_issue(issue_key)
    shaped = shape_issue_for_llm(raw_issue)

    result = await Runner.run(
        agent,
        "Summarize the following Jira ticket into the output schema. "
        "Be specific and concise.\n\n"
        f"ISSUE_JSON:\n{shaped}",
    )
    return result.final_output_as(JiraSummary)

async def summarize_and_update(issue_key: str) -> JiraSummary:
    """
    Summarizes the issue, posts a comment with key sections, and adds an RCA label.
    Returns the structured summary.
    """
    summary = await summarize_issue(issue_key)

    # 1) Post ADF comment with Key points / Next actions / Risks
    issue_url = f"{JIRA_BASE_URL}/browse/{summary.key}"
    adf = build_adf_comment(summary, issue_url)
    await post_jira_comment(summary.key, adf)

    # 2) Add RCA label (agent-proposed or default)
    rca_label = (summary.rca_label or "").strip() or "rca-needed"
    await add_issue_labels(summary.key, [rca_label])

    return summary


# ---------- CLI entry ----------

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python jira_summarizer.py <ISSUE_KEY>")
        sys.exit(2)
    _issue_key = sys.argv[1]

    # Run end-to-end: summarize, comment back, and label
    out = asyncio.run(summarize_and_update(_issue_key))
    print(out.model_dump_json(indent=2))
