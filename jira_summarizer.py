import os
import asyncio
from typing import Any, Dict, List, Optional
import re
import json
import shlex
import subprocess
from pathlib import Path


import httpx
from pydantic import BaseModel
from dotenv import load_dotenv

# --- OpenAI Agents SDK ---
from agents import Agent, Runner, set_default_openai_key
# (SDK docs / quickstart show Agent + Runner orchestration)  # :contentReference[oaicite:1]{index=1}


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
        # If your Server/DC is only v2, swap to /rest/api/2/issue/{issue_key}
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
    )

    # You can also pass a model explicitly using the OpenAI Responses model adapter
    # (see SDK docs). Defaults are fine for most use cases. :contentReference[oaicite:2]{index=2}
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


async def summarize_issue(issue_key: str) -> JiraSummary:
    agent = make_summarizer_agent()
    raw_issue = await fetch_issue(issue_key)
    shaped = shape_issue_for_llm(raw_issue)

    # Orchestrate a single-agent run. (See Runner.run in Quickstart.)  # :contentReference[oaicite:3]{index=3}
    result = await Runner.run(
        agent,
        "Summarize the following Jira ticket into the output schema. "
        "Be specific and concise.\n\n"
        f"ISSUE_JSON:\n{shaped}",
    )

    # Parse into our Pydantic model:
    return result.final_output_as(JiraSummary)


# ---------- CLI entry ----------

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python jira_summarizer.py <ISSUE_KEY>")
        sys.exit(2)
    issue_key = sys.argv[1]
    summary = asyncio.run(summarize_issue(issue_key))
    print(summary.model_dump_json(indent=2))
