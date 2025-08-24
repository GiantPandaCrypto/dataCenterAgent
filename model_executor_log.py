#!/usr/bin/env python3
"""
model_executor.py

Usage:
  # Summarize a Jira issue, post ADF comment, add RCA label, (optional) Slack/Email
  python model_executor.py ABC-123

  # Run a machine-readable runbook step (dry run by default)
  python model_executor.py --runbook mac.cpu.top3.terminate

  # Preview (dry-run, but executes safe read-only commands like `ps`)
  python model_executor.py --runbook mac.cpu.top3.terminate --preview

  # Execute a step with variables (approved = actually runs commands)
  python model_executor.py --runbook mac.cpu.top3.terminate PID=12345 --approve

  # Auto-detect compute saturation in ticket, preview top-3, comment results, open Terminal (macOS)
  python model_executor.py --auto-compute ECS-8 --preview --open-terminal
  # Human-speed typing in Terminal:
  python model_executor.py --auto-compute ECS-8 --preview --open-terminal-human --char-delay=0.08
  # Human-speed + interactive prompt in Terminal: kill / scale / none
  python model_executor.py --auto-compute ECS-8 --preview --interactive --char-delay=0.08

  # Search logs via MCP (or local fallback) — logs folder is next to this file by default
  python model_executor.py --logs "timeout"
  python model_executor.py --logs "OOMKilled" --mcp ISSUE=ECS-8

Environment (.env or exported):
  # OpenAI
  OPENAI_API_KEY=sk-...

  # Jira
  JIRA_BASE_URL=https://your-site.atlassian.net
  JIRA_EMAIL=you@example.com
  JIRA_API_TOKEN=your_api_token

  # Optional Slack (choose one)
  SLACK_WEBHOOK_URL=https://hooks.slack.com/services/XXX/YYY/ZZZ
  # or:
  # SLACK_BOT_TOKEN=xoxb-...
  # SLACK_CHANNEL_ID=C0123456789

  # Optional Email (SMTP)
  SMTP_HOST=smtp.gmail.com
  SMTP_PORT=587
  SMTP_STARTTLS=true
  SMTP_USER=you@gmail.com
  SMTP_PASS=your_app_password
  EMAIL_FROM=you@gmail.com
  EMAIL_TO=dev@yourco.com, you@yourco.com

  # Optional runbook location (defaults to ./runbook.txt)
  RUNBOOK_PATH=/path/to/runbook.txt

  # Optional: run auto-compute triage after summarizing
  AUTO_COMPUTE_ON_SUMMARY=true

  # MCP (optional)
  MCP_SERVER_CMD=/usr/local/bin/mcp-filesystem
  MCP_SERVER_ARGS_JSON=["--root","/absolute/path/to/logs"]
  MCP_CWD=/working/dir
  MCP_ENV_JSON={"FOO":"BAR"}

  # Logs local fallback (defaults to ./logs/*.log next to this file)
  LOG_PATHS=/var/log/*.log:/tmp/mylogs/*.log
"""

import os
import re
import sys
import json
import ssl
import smtplib
import shlex
import asyncio
import platform
import subprocess
import glob
import tempfile
import time
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel
from dotenv import load_dotenv

# OpenAI Agents SDK
from agents import Agent, Runner, set_default_openai_key, function_tool, RunContextWrapper

# Email stdlib
from email.message import EmailMessage

# Optional MCP client (graceful fallback if not installed)
try:
    from mcp import ClientSession  # type: ignore
    from mcp.transport.stdio import StdioServerParameters  # type: ignore
except Exception:
    ClientSession = None
    StdioServerParameters = None

load_dotenv()

# --------------------- ENV ---------------------

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

JIRA_BASE_URL = (os.environ.get("JIRA_BASE_URL") or "").rstrip("/")
JIRA_EMAIL = os.environ.get("JIRA_EMAIL")
JIRA_API_TOKEN = os.environ.get("JIRA_API_TOKEN")

# Slack
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")
SLACK_BOT_TOKEN = os.getenv("SLACK_BOT_TOKEN")
SLACK_CHANNEL_ID = os.getenv("SLACK_CHANNEL_ID")

# Email
SMTP_HOST = os.getenv("SMTP_HOST")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_STARTTLS = os.getenv("SMTP_STARTTLS", "true").lower() == "true"
SMTP_USER = os.getenv("SMTP_USER")
SMTP_PASS = os.getenv("SMTP_PASS")
EMAIL_FROM = os.getenv("EMAIL_FROM")
EMAIL_TO = [x.strip() for x in os.getenv("EMAIL_TO", "").split(",") if x.strip()]

# Runbook
RUNBOOK_PATH = os.getenv("RUNBOOK_PATH", str(Path(__file__).with_name("runbook.txt")))

# Logs (MCP + local fallback)
MCP_SERVER_CMD = os.getenv("MCP_SERVER_CMD")
MCP_SERVER_ARGS_JSON = os.getenv("MCP_SERVER_ARGS_JSON")
MCP_CWD = os.getenv("MCP_CWD")
MCP_ENV_JSON = os.getenv("MCP_ENV_JSON")

LOGS_DIR_DEFAULT = str(Path(__file__).with_name("logs"))
LOG_PATHS = os.getenv("LOG_PATHS", f"{LOGS_DIR_DEFAULT}/*.log")

# Preview mode (dry-run but executes safe inspection commands)
PREVIEW_SAFE = {"ps", "head", "awk", "cat", "printf", "echo", "python3"}

# --------------------- MODELS ---------------------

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
    rca_label: Optional[str] = None  # proposed RCA label

# --------------------- JIRA HELPERS ---------------------

def _jira_auth_headers() -> Dict[str, str]:
    import base64
    if not (JIRA_EMAIL and JIRA_API_TOKEN):
        raise RuntimeError("Missing JIRA_EMAIL or JIRA_API_TOKEN")
    token = base64.b64encode(f"{JIRA_EMAIL}:{JIRA_API_TOKEN}".encode()).decode()
    return {"Authorization": f"Basic {token}", "Accept": "application/json"}

async def fetch_issue(issue_key: str) -> Dict[str, Any]:
    if not JIRA_BASE_URL:
        raise RuntimeError("Missing JIRA_BASE_URL")
    fields = [
        "summary", "description", "status", "priority", "labels",
        "reporter", "assignee", "created", "updated", "issuetype",
    ]
    params = {"fields": ",".join(fields)}
    headers = _jira_auth_headers()

    async with httpx.AsyncClient(timeout=30.0) as client:
        issue_url = f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}"
        r = await client.get(issue_url, params=params, headers=headers)
        r.raise_for_status()
        issue = r.json()

        comments_url = f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}/comment"
        rc = await client.get(comments_url, headers=headers, params={"maxResults": 100})
        rc.raise_for_status()
        comments = rc.json().get("comments", [])

    issue["__comments"] = comments
    return issue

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

def _adf_code_block(text: str, lang: str = "bash") -> Dict[str, Any]:
    return {"type": "codeBlock", "attrs": {"language": lang},
            "content": [{"type": "text", "text": text}]}

def build_adf_comment(summary: JiraSummary, issue_url: str) -> Dict[str, Any]:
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

def build_adf_logs_comment(issue_key: str, *, query: str, mode: str, snippets: List[str]) -> Dict[str, Any]:
    issue_url = f"{JIRA_BASE_URL}/browse/{issue_key}"
    return {
        "type": "doc",
        "version": 1,
        "content": [
            _adf_heading("🤖 Logs query", level=2),
            _adf_text_para(f"Query: {query} | Mode: {mode}"),
            _adf_heading("Matches (sample)"),
            _adf_code_block("\n".join(snippets) or "(no matches)", lang="bash"),
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Ticket: "},
                    {"type": "text", "text": issue_url, "marks": [{"type": "link", "attrs": {"href": issue_url}}]},
                ],
            },
        ],
    }

async def post_jira_comment(issue_key: str, adf_doc: Dict[str, Any]) -> None:
    url = f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}/comment"
    headers = _jira_auth_headers() | {"Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.post(url, headers=headers, json={"body": adf_doc})
        r.raise_for_status()

async def add_issue_labels(issue_key: str, labels_to_add: List[str]) -> None:
    labels_to_add = [lbl for lbl in (labels_to_add or []) if lbl]
    if not labels_to_add:
        return
    url = f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}"
    headers = _jira_auth_headers() | {"Content-Type": "application/json"}
    payload = {"update": {"labels": [{"add": lbl} for lbl in labels_to_add]}}
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.put(url, headers=headers, json=payload)
        r.raise_for_status()

def open_terminal_and_run(
    command: str,
    *,
    human_speed: bool = False,
    char_delay: float = 0.05,
    start_delay: float = 0.4,
    new_tab: bool = True
) -> None:
    """On macOS, open Terminal.app and run the given command visibly.
    If human_speed=True, type it character-by-character with a delay.
    """
    if platform.system() != "Darwin":
        return

    def _escape(s: str) -> str:
        return s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")

    if not human_speed:
        safe_cmd = _escape(command)
        script = f'''
        tell application "Terminal"
          activate
          do script "{safe_cmd}"
        end tell
        '''
    else:
        safe_cmd = _escape(command)
        script = f'''
        set cmd to "{safe_cmd}"
        tell application "Terminal"
          activate
          if (count of windows) = 0 then
            do script "" -- new window
          else
            -- leave as-is; new tab may be opened below
          end if
        end tell
        delay {start_delay}
        tell application "System Events"
          tell process "Terminal"
            if {str(new_tab).lower()} then
              keystroke "t" using command down
              delay 0.25
            end if
            set chars to characters of cmd
            repeat with c in chars
              keystroke (contents of c)
              delay {char_delay}
            end repeat
            key code 36 -- Return
          end tell
        end tell
        '''
    try:
        subprocess.run(["osascript", "-e", script], check=False)
    except Exception as e:
        print(f"Terminal launch error: {e}")

# --------------------- AGENT ---------------------

def make_summarizer_agent() -> Agent:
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
        "Choose from ['rca-needed','rca-code','rca-config','rca-infra','rca-network',"
        "'rca-dependency','rca-data','rca-ops','rca-third-party','rca-unknown']. "
        "If unsure, use 'rca-needed'."
    )

    # Attach tools at creation; both are strict-schema-friendly
    return Agent(
        name="Jira Summarizer",
        instructions=instructions,
        output_type=JiraSummary,
        tools=[run_runbook_step, logs_query_mcp],
    )

def _pluck_safe_text(adf_or_text: Any) -> str:
    try:
        texts: List[str] = []
        def walk(node: Any):
            if isinstance(node, dict):
                if "text" in node and isinstance(node["text"], str):
                    texts.append(node["text"])
                for v in node.values():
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
    result = await Runner.run(
        agent,
        "Summarize the following Jira ticket into the output schema. "
        "Be specific and concise.\n\n"
        f"ISSUE_JSON:\n{shaped}",
    )
    return result.final_output_as(JiraSummary)

# --------------------- NOTIFICATION HELPERS ---------------------

def format_summary_text(summary: JiraSummary, issue_url: str) -> str:
    lines = [
        f"[{summary.key}] {summary.title}",
        f"Status: {summary.status} | Priority: {summary.priority or '-'}",
        f"Assignee: {summary.assignee or '-'} | Reporter: {summary.reporter or '-'}",
        f"One-liner: {summary.one_line}",
        "",
        "Key points:",
        *( [f"• {p}" for p in (summary.key_points or [])] or ["• -"] ),
        "",
        "Next actions:",
        *( [f"• {a}" for a in (summary.next_actions or [])] or ["• -"] ),
        "",
        "Risks:",
        *( [f"• {r}" for r in (summary.risks or [])] or ["• -"] ),
        "",
        f"Open in Jira: {issue_url}",
    ]
    return "\n".join(lines)

def format_summary_html(summary: JiraSummary, issue_url: str) -> str:
    def li(items):
        return "".join(f"<li>{x}</li>" for x in (items or [])) or "<li>-</li>"
    return f"""
    <html><body>
      <h2>[{summary.key}] {summary.title}</h2>
      <p><b>Status:</b> {summary.status} &nbsp;|&nbsp; <b>Priority:</b> {summary.priority or '-'}<br/>
         <b>Assignee:</b> {summary.assignee or '-'} &nbsp;|&nbsp; <b>Reporter:</b> {summary.reporter or '-'}</p>
      <p><b>One-liner:</b> {summary.one_line}</p>
      <h3>Key points</h3>
      <ul>{li(summary.key_points)}</ul>
      <h3>Next actions</h3>
      <ul>{li(summary.next_actions)}</ul>
      <h3>Risks</h3>
      <ul>{li(summary.risks)}</ul>
      <p><a href="{issue_url}">Open in Jira</a></p>
    </body></html>
    """.strip()

def build_slack_blocks(summary: JiraSummary, issue_url: str) -> List[dict]:
    blocks: List[dict] = [
        {"type": "header", "text": {"type": "plain_text", "text": f"{summary.key}: {summary.title}"}},
        {"type": "section", "fields": [
            {"type": "mrkdwn", "text": f"*Status:*\n{summary.status}"},
            {"type": "mrkdwn", "text": f"*Priority:*\n{summary.priority or '-'}"},
            {"type": "mrkdwn", "text": f"*Assignee:*\n{summary.assignee or '-'}"},
            {"type": "mrkdwn", "text": f"*Reporter:*\n{summary.reporter or '-'}"},
        ]},
        {"type": "section", "text": {"type": "mrkdwn", "text": f"*One-liner:* {summary.one_line}\n<{issue_url}|Open in Jira>"}},
        {"type": "divider"},
        {"type": "section", "text": {"type": "mrkdwn", "text": "*Key points:*\n" + ("\n".join(f"• {p}" for p in (summary.key_points or [])) or "• -")}},
    ]
    if summary.next_actions:
        blocks += [{"type": "section", "text": {"type": "mrkdwn", "text": "*Next actions:*\n" + "\n".join(f"• {a}" for a in summary.next_actions)}}]
    if summary.risks:
        blocks += [{"type": "section", "text": {"type": "mrkdwn", "text": "*Risks:*\n" + "\n".join(f"• {r}" for r in summary.risks)}}]
    return blocks

async def notify_slack(summary: JiraSummary) -> None:
    issue_url = f"{JIRA_BASE_URL}/browse/{summary.key}"
    text = f"[{summary.key}] {summary.title} — {summary.one_line}\n{issue_url}"
    blocks = build_slack_blocks(summary, issue_url)

    if SLACK_WEBHOOK_URL:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(SLACK_WEBHOOK_URL, json={"text": text, "blocks": blocks})
            resp.raise_for_status()
        print("Slack: sent via webhook")
        return

    if SLACK_BOT_TOKEN and SLACK_CHANNEL_ID:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                "https://slack.com/api/chat.postMessage",
                headers={
                    "Authorization": f"Bearer {SLACK_BOT_TOKEN}",
                    "Content-Type": "application/json; charset=utf-8",
                },
                json={"channel": SLACK_CHANNEL_ID, "text": text, "blocks": blocks},
            )
            data = resp.json()
            if not data.get("ok"):
                raise RuntimeError(f"Slack API error: {data.get('error')}")
        print("Slack: sent via bot")
        return

    print("Slack: skipped (set SLACK_WEBHOOK_URL or SLACK_BOT_TOKEN + SLACK_CHANNEL_ID)")

def send_email(summary: JiraSummary) -> None:
    if not (SMTP_HOST and EMAIL_FROM and EMAIL_TO):
        print("Email: skipped (missing SMTP_HOST/EMAIL_FROM/EMAIL_TO)")
        return

    issue_url = f"{JIRA_BASE_URL}/browse/{summary.key}"
    subject = f"[Jira] {summary.key} — {summary.title}"
    text = format_summary_text(summary, issue_url)
    html = format_summary_html(summary, issue_url)

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = EMAIL_FROM
    msg["To"] = ", ".join(EMAIL_TO)
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")

    context = ssl.create_default_context()
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as s:
        if SMTP_STARTTLS:
            s.starttls(context=context)
        if SMTP_USER and SMTP_PASS:
            s.login(SMTP_USER, SMTP_PASS)
        s.send_message(msg)
    print("Email: sent")

# --------------------- SUMMARIZE + WRITE BACK ---------------------

async def summarize_and_update(issue_key: str) -> JiraSummary:
    summary = await summarize_issue(issue_key)

    issue_url = f"{JIRA_BASE_URL}/browse/{summary.key}"
    adf = build_adf_comment(summary, issue_url)
    await post_jira_comment(summary.key, adf)

    rca_label = (summary.rca_label or "").strip() or "rca-needed"
    await add_issue_labels(summary.key, [rca_label])

    try:
        await notify_slack(summary)
    except Exception as e:
        print(f"Slack error: {e}")
    try:
        send_email(summary)
    except Exception as e:
        print(f"Email error: {e}")

    if os.getenv("AUTO_COMPUTE_ON_SUMMARY", "false").lower() == "true":
        try:
            await autorun_compute_for_issue(issue_key=summary.key, approve=False, preview=True, open_terminal=False)
        except Exception as e:
            print(f"Auto-compute triage failed: {e}")

    return summary

# --------------------- RUNBOOK PARSER + EXECUTOR ---------------------

class RunbookStep(BaseModel):
    step_id: str
    commands: List[str]
    allowlist: List[str] = []
    guardrails: Dict[str, Any] = {}
    verdict: Optional[str] = None
    notes: Optional[str] = None

class RunbookStore:
    def __init__(self, path: str = RUNBOOK_PATH):
        self.path = path
        self._text = None
        self._steps: Dict[str, RunbookStep] = {}

    def load(self) -> None:
        p = Path(self.path)
        if not p.exists():
            raise FileNotFoundError(f"runbook not found at {p}")
        self._text = p.read_text(encoding="utf-8")
        self._parse_steps()

    def _parse_steps(self) -> None:
        self._steps.clear()
        self._steps = {}
        for m in re.finditer(r"```json\s*(\{.*?\})\s*```", self._text, re.DOTALL):
            try:
                obj = json.loads(m.group(1))
            except Exception:
                continue
            if isinstance(obj, dict) and "step_id" in obj and "commands" in obj:
                step = RunbookStep(**obj)
                self._steps[step.step_id] = step

    def get(self, step_id: str) -> RunbookStep:
        if self._text is None:
            self.load()
        if step_id not in self._steps:
            raise KeyError(f"step_id '{step_id}' not found in {self.path}")
        return self._steps[step_id]

def _sanitize_vars(vars: Dict[str, str]) -> Dict[str, str]:
    safe = {}
    for k, v in vars.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise ValueError(f"invalid variable name: {k}")
        if not re.fullmatch(r"[A-Za-z0-9._@:/-]+", str(v)):
            raise ValueError(f"variable {k} has unsafe value: {v!r}")
        safe[k] = str(v)
    return safe

def _expand_vars(cmd: str, vars: Dict[str, str]) -> str:
    out = cmd
    for k, v in vars.items():
        out = out.replace("${" + k + "}", v)
    return out

def _needs_shell(cmd: str) -> bool:
    return any(op in cmd for op in ["|", ">", "<", "&&", "||", ";", "$(", "`"])

def _first_token(cmd: str) -> str:
    try:
        return shlex.split(cmd, posix=True)[0]
    except Exception:
        return cmd.strip().split(" ", 1)[0]

def _allowed(token: str, allowlist: List[str]) -> bool:
    return token in (allowlist or [])

def _denied(cmd: str, deny_patterns: List[str]) -> bool:
    for pat in (deny_patterns or []):
        if re.search(pat, cmd):
            return True
    return False

def runbook_execute(
    step: RunbookStep,
    variables: Dict[str, str],
    *,
    approve: bool = False,
    dry_run: bool = True,
    preview: bool = False,
    timeout: Optional[int] = 120,
) -> Dict[str, Any]:
    """
    Execute a runbook step safely with allowlist + deny-pattern guardrails.
    If dry_run=True and preview=True, executes only PREVIEW_SAFE commands (e.g., `ps`)
    so you can see live state without taking actions.
    """
    vars = _sanitize_vars(variables)
    deny_patterns = step.guardrails.get("deny_patterns") or []
    human_required = bool(step.guardrails.get("human_approval_required"))

    # Allow preview (read-only) even if human approval is required
    if human_required and not approve and not preview:
        return {
            "step_id": step.step_id,
            "approved": False,
            "skipped": True,
            "reason": "human approval required",
        }

    results = []
    for raw in step.commands:
        cmd = _expand_vars(raw, vars).strip()

        # guardrails
        if _denied(cmd, deny_patterns):
            results.append({
                "command": cmd,
                "skipped": True,
                "reason": "matched deny pattern",
            })
            continue

        token = _first_token(cmd)
        if not _allowed(token, step.allowlist):
            results.append({
                "command": cmd,
                "skipped": True,
                "reason": f"'{token}' not in allowlist",
            })
            continue

        # dry-run / preview logic
        if dry_run:
            if preview and _first_token(cmd) in PREVIEW_SAFE:
                if "${" in cmd and not vars:
                    results.append({"command": cmd, "preview": True, "skipped": True, "reason": "missing variable(s) in preview"})
                    continue
                try:
                    if _needs_shell(cmd):
                        proc = subprocess.run(
                            ["/bin/bash", "-lc", cmd],
                            capture_output=True, text=True, timeout=timeout, check=False
                        )
                    else:
                        proc = subprocess.run(
                            shlex.split(cmd),
                            capture_output=True, text=True, timeout=timeout, check=False
                        )
                    results.append({
                        "command": cmd,
                        "preview": True,
                        "exit_code": proc.returncode,
                        "stdout": proc.stdout.splitlines()[-200:],
                        "stderr": proc.stderr.splitlines()[-200:],
                    })
                except subprocess.TimeoutExpired as e:
                    results.append({
                        "command": cmd, "preview": True, "timeout": True,
                        "stdout": (e.stdout or "").splitlines(),
                        "stderr": (e.stderr or "").splitlines(),
                    })
                except Exception as e:
                    results.append({"command": cmd, "preview": True, "error": str(e)})
                continue
            results.append({"command": cmd, "dry_run": True})
            continue

        # approved execution
        try:
            if _needs_shell(cmd):
                proc = subprocess.run(
                    ["/bin/bash", "-lc", cmd],
                    capture_output=True, text=True, timeout=timeout, check=False
                )
            else:
                proc = subprocess.run(
                    shlex.split(cmd),
                    capture_output=True, text=True, timeout=timeout, check=False
                )
            results.append({
                "command": cmd,
                "exit_code": proc.returncode,
                "stdout": proc.stdout.splitlines()[-200:],
                "stderr": proc.stderr.splitlines()[-200:],
            })
        except subprocess.TimeoutExpired as e:
            results.append({
                "command": cmd,
                "timeout": True,
                "stdout": (e.stdout or "").splitlines(),
                "stderr": (e.stderr or "").splitlines(),
            })
        except Exception as e:
            results.append({
                "command": cmd,
                "error": str(e),
            })

    verdict = "pass"
    for r in results:
        if r.get("error") or r.get("timeout") or (r.get("exit_code", 0) != 0 and not r.get("dry_run") and not r.get("preview")):
            verdict = "fail"
            break
    if all(r.get("dry_run") or r.get("preview") for r in results):
        verdict = "unknown"

    resp = {
        "step_id": step.step_id,
        "approved": not dry_run,
        "dry_run": dry_run,
        "preview": preview,
        "results": results,
        "verdict": verdict,
        "notes": step.notes,
    }
    if dry_run and preview:
        resp["note"] = (
            "PREVIEW MODE: Executed only read-only inspection commands "
            f"({', '.join(sorted(PREVIEW_SAFE))}); potentially destructive actions remained dry-run."
        )
    return resp

def runbook_run(
    step_id: str,
    variables: Dict[str, str],
    approve: bool = False,
    dry_run: bool = True,
    preview: bool = False
) -> Dict[str, Any]:
    """Thin wrapper that loads the step from runbook.txt and executes it."""
    rb = RunbookStore()
    step = rb.get(step_id)
    return runbook_execute(
        step,
        variables or {},
        approve=approve,
        dry_run=dry_run,
        preview=preview
    )

# --------------------- TOOLS (LLM-callable) ---------------------

@function_tool(name_override="run_runbook_step")
async def run_runbook_step(
    ctx: RunContextWrapper[Any],
    step_id: str,
    variables_json: Optional[str] = None,  # JSON string (strict schema-friendly)
    approve: bool = False,
    preview: bool = False,
    timeout: Optional[int] = 120,
) -> str:
    """
    Execute a machine-readable step from runbook.txt with guardrails.
    """
    var_map: Dict[str, str] = {}
    if variables_json:
        try:
            data = json.loads(variables_json)
            if not isinstance(data, dict):
                raise ValueError("variables_json must be a JSON object")
            var_map = {str(k): str(v) for k, v in data.items()}
        except Exception as e:
            return json.dumps({"error": "invalid variables_json", "detail": str(e)})

    rb = RunbookStore()
    step = rb.get(step_id)
    result = runbook_execute(
        step,
        var_map,
        approve=approve,
        dry_run=not approve,
        preview=preview,
        timeout=timeout,
    )
    return json.dumps(result)

# ------ Logs MCP (with local fallback) ------

def default_logs_resource_uris() -> str:
    """
    Return JSON array of file:// URIs for all *.log in ./logs next to this script.
    Useful default for MCP filesystem server.
    """
    d = Path(LOGS_DIR_DEFAULT)
    uris = [f"file://{p.resolve()}" for p in d.glob("*.log")]
    return json.dumps(uris)

def _local_logs_query_impl(
    query: str,
    *,
    globs_str: str = LOG_PATHS,
    max_matches: int = 50,
    tail_lines: int = 100,
) -> Dict[str, Any]:
    patterns = [g for g in globs_str.split(":") if g]
    paths: List[str] = []
    for pat in patterns:
        paths.extend(glob.glob(pat))
    results = []
    tails = []
    for p in sorted(set(paths)):
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            file_matches = []
            for idx, line in enumerate(lines, 1):
                if len(file_matches) >= max_matches:
                    break
                if query.lower() in line.lower():
                    file_matches.append({"line_no": idx, "line": line.rstrip("\n")})
            results.append({"path": p, "query": query, "matches": file_matches})
            tails.append({"path": p, "tail": [ln.rstrip("\n") for ln in lines[-tail_lines:]]})
        except Exception as e:
            results.append({"path": p, "error": str(e)})
    return {
        "mode": "local-fallback",
        "query": query,
        "patterns": patterns,
        "results": results,
        "tails": tails,
    }

async def _mcp_logs_query_impl(
    query: str,
    *,
    resource_uris: Optional[List[str]] = None,
    server_cmd: Optional[str] = None,
    server_args: Optional[List[str]] = None,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    max_matches: int = 50,
    tail_lines: int = 100,
) -> Dict[str, Any]:
    if ClientSession is None or StdioServerParameters is None:
        raise RuntimeError("mcp not installed")

    params = StdioServerParameters(
        command=server_cmd or MCP_SERVER_CMD,
        args=(server_args if server_args is not None else json.loads(MCP_SERVER_ARGS_JSON) if MCP_SERVER_ARGS_JSON else []),
        cwd=cwd or MCP_CWD,
        env=(env if env is not None else json.loads(MCP_ENV_JSON) if MCP_ENV_JSON else {}),
    )

    matches: List[Dict[str, Any]] = []
    tails: List[Dict[str, Any]] = []

    async with ClientSession(params) as session:
        for uri in (resource_uris or []):
            try:
                r = await session.read_resource(uri)
                text = r.text if hasattr(r, "text") else (r.get("text") if isinstance(r, dict) else "")
                text = text if isinstance(text, str) else str(text)
                local_matches = []
                for ln, line in enumerate(text.splitlines(), 1):
                    if len(local_matches) >= max_matches:
                        break
                    if query.lower() in line.lower():
                        local_matches.append({"line_no": ln, "line": line})
                last_lines = text.splitlines()[-tail_lines:]
                matches.append({"uri": uri, "query": query, "matches": local_matches})
                tails.append({"uri": uri, "tail": last_lines})
            except Exception as e:
                matches.append({"uri": uri, "error": str(e)})

    return {
        "mode": "mcp",
        "query": query,
        "matches": matches,
        "tails": tails,
    }

@function_tool(name_override="logs_query_mcp")
async def logs_query_mcp(
    ctx: RunContextWrapper[Any],
    query: str,
    resource_uris_json: Optional[str] = None,   # JSON array of file:// URIs (MCP); defaults to ./logs/*.log if omitted
    use_mcp: bool = False,                       # set True to try MCP first; falls back if MCP not configured
    max_matches: int = 50,
    tail_lines: int = 100,
    issue_key_for_comment: Optional[str] = None, # if set, post a compact note to Jira
) -> str:
    """
    Search logs via MCP (filesystem server) or local fallback (./logs/*.log by default).
    Returns JSON. If issue_key_for_comment is provided, posts an ADF comment to Jira with a sample of matches.
    """
    # Parse URIs JSON (if provided)
    uris: Optional[List[str]] = None
    if resource_uris_json:
        try:
            parsed = json.loads(resource_uris_json)
            if isinstance(parsed, list):
                uris = [str(u) for u in parsed]
        except Exception:
            pass

    data: Dict[str, Any]
    mode_used = "local-fallback"

    try_mcp = bool(use_mcp and (ClientSession is not None) and (StdioServerParameters is not None) and (MCP_SERVER_CMD or MCP_SERVER_ARGS_JSON))
    if try_mcp:
        try:
            data = await _mcp_logs_query_impl(
                query,
                resource_uris=uris,
                server_cmd=MCP_SERVER_CMD,
                server_args=json.loads(MCP_SERVER_ARGS_JSON) if MCP_SERVER_ARGS_JSON else None,
                cwd=MCP_CWD,
                env=json.loads(MCP_ENV_JSON) if MCP_ENV_JSON else None,
                max_matches=max_matches,
                tail_lines=tail_lines,
            )
            mode_used = "mcp"
        except Exception as e:
            # Fall back to local on any MCP error
            data = _local_logs_query_impl(query, globs_str=LOG_PATHS, max_matches=max_matches, tail_lines=tail_lines)
            data["mcp_error"] = str(e)
            mode_used = "local-fallback"
    else:
        data = _local_logs_query_impl(query, globs_str=LOG_PATHS, max_matches=max_matches, tail_lines=tail_lines)

    # Optional: post a compact ADF comment back to Jira
    if issue_key_for_comment:
        snippets: List[str] = []
        if mode_used == "mcp":
            for entry in data.get("matches", []):
                uri = entry.get("uri", "")
                for m in entry.get("matches", [])[:10]:
                    snippets.append(f"{uri}:{m.get('line_no')}: {m.get('line')}")
        else:
            for entry in data.get("results", []):
                path = entry.get("path", "")
                for m in entry.get("matches", [])[:10]:
                    snippets.append(f"{path}:{m.get('line_no')}: {m.get('line')}")

        adf = build_adf_logs_comment(
            issue_key_for_comment,
            query=query,
            mode=mode_used,
            snippets=snippets
        )
        try:
            await post_jira_comment(issue_key_for_comment, adf)
        except Exception as e:
            data["jira_comment_error"] = str(e)

    return json.dumps(data)

# --------------------- AUTO-COMPUTE TRIAGE ---------------------

COMPUTE_KEYWORDS = [
    r"\bhigh cpu\b", r"\bcpu spike\b", r"\bcompute (limit|quota|saturation)\b",
    r"\butili[sz]ation (high|spike|> ?\d+%|exceed)", r"\bload average\b",
    r"\boverutili[sz]ed\b", r"\bpegged cpu\b", r"\bhot process\b"
]

def _blob_for_detection(shaped: Dict[str, Any]) -> str:
    parts = [shaped.get("summary") or "", shaped.get("description_text") or ""]
    for c in shaped.get("comments", []):
        parts.append((c.get("body") or "")[:2000])
    return "\n".join(parts).lower()

def detect_compute_signal(shaped: Dict[str, Any]) -> Optional[str]:
    """Return a reason string if the issue likely indicates compute saturation."""
    blob = _blob_for_detection(shaped)
    for pat in COMPUTE_KEYWORDS:
        if re.search(pat, blob):
            return f"matched pattern: {pat}"
    labels = [lbl.lower() for lbl in (shaped.get("labels") or [])]
    for lbl in labels:
        if lbl in {"alert:cpu-high", "compute-hot", "perf-cpu"}:
            return f"label: {lbl}"
    return None

def _extract_top3_lines(results: Dict[str, Any]) -> List[str]:
    """Find stdout lines from the 'ps ... head -n 4' command; skip header."""
    for r in results.get("results", []):
        cmd = r.get("command", "")
        if cmd.startswith("ps -Ao ") and "head -n 4" in cmd and (r.get("stdout") or r.get("preview")):
            lines = r.get("stdout") or []
            return lines[1:4] if len(lines) >= 4 else lines
    return []

def build_adf_autorun_comment(issue_key: str, autorun_json: Dict[str, Any]) -> Dict[str, Any]:
    issue_url = f"{JIRA_BASE_URL}/browse/{issue_key}"
    top3 = _extract_top3_lines(autorun_json)
    header = _adf_heading("🤖 Auto-triage: Compute Utilization", level=2)
    note = autorun_json.get("note") or "Auto-triage preview executed (read-only)."
    body = [
        _adf_text_para(f"Step: {autorun_json['step_id']} | Approved: {autorun_json['approved']} | "
                       f"Preview: {autorun_json.get('preview', False)} | Verdict: {autorun_json.get('verdict','unknown')}"),
        _adf_text_para(note),
        _adf_heading("Top 3 CPU (live)"),
        _adf_code_block("\n".join(top3) or "(no output)"),
        _adf_heading("Raw JSON (tail)"),
        _adf_code_block(json.dumps(autorun_json, indent=2)[:5000], lang="json"),
        {
            "type": "paragraph",
            "content": [
                {"type": "text", "text": "Ticket: "},
                {"type": "text", "text": issue_url, "marks": [{"type": "link", "attrs": {"href": issue_url}}]},
            ],
        },
    ]
    return {"type": "doc", "version": 1, "content": [header, *body]}

def prepare_cpu_triage_script(issue_key: Optional[str]) -> str:
    """
    Write a small interactive script to /tmp that:
      - shows top 3 CPU processes
      - prompts: kill top / scale / none
      - protects core macOS processes from being killed
      - triggers your runbook step for scaling when chosen
    Returns the absolute path to the script.
    """
    py = shlex.quote(sys.executable)
    me = shlex.quote(str(Path(__file__).resolve()))
    iss = issue_key or "UNKNOWN"

    script = textwrap.dedent(f"""\
        #!/usr/bin/env bash
        ps -Ao pid,pcpu,pmem,user,comm -r | head -n 4
        echo
        read -r -p "Action? [k]ill top/[s]cale/[n]one: " a
        case "$a" in
          [Kk])
            top_pid=$(ps -Ao pid,pcpu,comm -r | awk 'NR==2{{print $1}}')
            comm=$(ps -o comm= -p "$top_pid" 2>/dev/null | awk '{{print $1}}')
            case "$comm" in
              kernel_task|WindowServer|launchd|sysmond|loginwindow|mds|mdworker*)
                echo "Refusing to kill protected process ($comm)."
                ;;
              *)
                echo "Sending TERM to $top_pid ($comm)..."
                kill -TERM "$top_pid" 2>/dev/null || true
                sleep 5
                if ps -p "$top_pid" >/dev/null 2>&1; then
                  echo "Still running; sending KILL..."
                  kill -KILL "$top_pid" 2>/dev/null || true
                fi
                ;;
            esac
            ;;
          [Ss])
            echo "Triggering horizontal scale via runbook ..."
            {py} {me} --runbook infra.scale.horizontal ISSUE_KEY={shlex.quote(iss)} --approve
            ;;
          *)
            echo "No action taken."
            ;;
        esac
    """)

    tmp = Path(tempfile.gettempdir()) / f"cpu_triage_{os.getpid()}_{int(time.time())}.sh"
    tmp.write_text(script, encoding="utf-8")
    os.chmod(tmp, 0o700)
    return str(tmp)

def build_cpu_triage_one_liner(issue_key: Optional[str]) -> str:
    path = prepare_cpu_triage_script(issue_key)
    return f"bash {shlex.quote(path)}"

async def autorun_compute_for_issue(
    issue_key: str,
    *,
    approve: bool = False,
    preview: bool = True,
    open_terminal: bool = False,
    open_terminal_human: bool = False,
    char_delay: float = 0.06,
    interactive_prompt: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    If the issue appears to be compute-saturated, run the macOS top-CPU step,
    optionally open Terminal (interactive prompt available), and comment results back to Jira.
    """
    raw = await fetch_issue(issue_key)
    shaped = shape_issue_for_llm(raw)
    reason = detect_compute_signal(shaped)
    if not reason:
        print("Auto-triage: compute signal not detected; skipping.")
        return None

    print(f"Auto-triage trigger: {reason}")
    step_id = "mac.cpu.top3.terminate"

    # For on-screen visibility, run inspection or interactive prompt in Terminal (macOS)
    if open_terminal and platform.system() == "Darwin":
        cmd = (
            build_cpu_triage_one_liner(issue_key)  # interactive prompt path
            if interactive_prompt
            else 'ps -Ao pid,pcpu,pmem,user,comm -r | head -n 4'  # just show top 3
        )
        open_terminal_and_run(
            cmd,
            human_speed=open_terminal_human,
            char_delay=char_delay,
            start_delay=0.6,
            new_tab=True
        )

    # Execute via runbook engine (preview safe by default)
    autorun_result = runbook_run(step_id, variables={}, approve=approve, dry_run=not approve, preview=preview)

    # Comment back to Jira
    adf = build_adf_autorun_comment(issue_key, autorun_result)
    await post_jira_comment(issue_key, adf)
    print("Auto-triage: posted results to Jira.")
    return autorun_result

# --------------------- __main__ ---------------------

if __name__ == "__main__":
    # Runbook mode
    if len(sys.argv) >= 2 and sys.argv[1] == "--runbook":
        if len(sys.argv) < 3:
            print("usage: python model_executor.py --runbook <STEP_ID> [VAR=VAL ...] [--approve] [--dry-run] [--preview]")
            sys.exit(2)
        step_id = sys.argv[2]
        approve = "--approve" in sys.argv
        dry_run = "--dry-run" in sys.argv or not approve  # default to dry-run unless approved
        preview = "--preview" in sys.argv
        vars: Dict[str, str] = {}
        for arg in sys.argv[3:]:
            if arg.startswith("--"):
                continue
            if "=" in arg:
                k, v = arg.split("=", 1)
                vars[k] = v
        result = runbook_run(step_id, vars, approve=approve, dry_run=dry_run, preview=preview)
        print(json.dumps(result, indent=2))
        sys.exit(0)

    # Auto-compute triage: detect + run + comment
    if len(sys.argv) >= 2 and sys.argv[1] == "--auto-compute":
        if len(sys.argv) < 3:
            print("usage: python model_executor.py --auto-compute <ISSUE_KEY> [--approve] [--preview] [--open-terminal] [--open-terminal-human] [--interactive] [--char-delay=0.06]")
            sys.exit(2)
        issue_key = sys.argv[2]
        approve = "--approve" in sys.argv
        preview = "--preview" in sys.argv or not approve  # default to preview
        open_term = "--open-terminal" in sys.argv
        open_term_human = "--open-terminal-human" in sys.argv
        interactive = "--interactive" in sys.argv
        char_delay = 0.06
        for arg in sys.argv:
            if arg.startswith("--char-delay="):
                try:
                    char_delay = float(arg.split("=", 1)[1])
                except Exception:
                    pass
        result = asyncio.run(autorun_compute_for_issue(
            issue_key,
            approve=approve,
            preview=preview,
            open_terminal=open_term or open_term_human or interactive,
            open_terminal_human=open_term_human or interactive,
            char_delay=char_delay,
            interactive_prompt=interactive
        ))
        if result:
            print(json.dumps(result, indent=2))
        sys.exit(0)

    # Logs search (MCP or local fallback)
    if len(sys.argv) >= 2 and sys.argv[1] == "--logs":
        if len(sys.argv) < 3:
            print("usage: python model_executor.py --logs <QUERY> [--mcp] [ISSUE=<JIRA_KEY>] [resource_uris_json='[...]']")
            sys.exit(2)
        query = sys.argv[2]
        use_mcp = ("--mcp" in sys.argv)
        issue_key = None
        resource_uris_json = None
        for arg in sys.argv[3:]:
            if arg.startswith("ISSUE="):
                issue_key = arg.split("=", 1)[1]
            elif arg.startswith("resource_uris_json="):
                resource_uris_json = arg.split("=", 1)[1]
        # Call the same tool the agent uses, so behavior is identical & Jira posts work
        out_json = asyncio.run(
            logs_query_mcp(
                RunContextWrapper({}),
                query=query,
                resource_uris_json=(resource_uris_json or default_logs_resource_uris()),
                use_mcp=use_mcp,
                issue_key_for_comment=issue_key
            )
        )
        print(json.dumps(json.loads(out_json), indent=2))
        sys.exit(0)

    # Jira summarize-and-update
    if len(sys.argv) < 2:
        print("usage: python model_executor.py <ISSUE_KEY>\n"
              "       python model_executor.py --runbook <STEP_ID> [VAR=VAL ...] [--approve] [--dry-run] [--preview]\n"
              "       python model_executor.py --auto-compute <ISSUE_KEY> [--approve] [--preview] [--open-terminal] [--open-terminal-human] [--interactive] [--char-delay=0.06]\n"
              "       python model_executor.py --logs <QUERY> [--mcp] [ISSUE=<JIRA_KEY>] [resource_uris_json='[...]']")
        sys.exit(2)

    issue_key = sys.argv[1]
    summary = asyncio.run(summarize_and_update(issue_key))
    print(summary.model_dump_json(indent=2))
