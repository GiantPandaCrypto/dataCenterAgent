#!/usr/bin/env python3
"""
logger_mcp.py — Search logs and post results to a Jira ticket.

Usage:
  python logger_mcp.py <ISSUE_KEY> <QUERY> [--mcp] [--uris-json JSON] [--max N] [--tail N]

Examples:
  python logger_mcp.py ECS-8 "OOMKilled"
  python logger_mcp.py ECS-8 "timeout" --mcp
  python logger_mcp.py ECS-8 "error" --mcp --uris-json '["file:///var/log/app.log"]'

Env (Jira):
  JIRA_BASE_URL=https://your-site.atlassian.net
  JIRA_EMAIL=you@example.com
  JIRA_API_TOKEN=your_api_token

Optional (logs + MCP):
  LOG_PATHS=./logs/*.log:/var/log/*.log
  MCP_SERVER_CMD=/usr/local/bin/mcp-filesystem
  MCP_SERVER_ARGS_JSON=["--root","/absolute/path/to/logs"]
  MCP_CWD=/some/dir
  MCP_ENV_JSON={"FOO":"BAR"}
"""

import os
import sys
import json
import base64
import glob
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

# Optional: load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Optional MCP imports (gracefully handled if not installed)
try:
    from mcp import ClientSession  # type: ignore
    from mcp.transport.stdio import StdioServerParameters  # type: ignore
except Exception:
    ClientSession = None
    StdioServerParameters = None

# ---------------- Env ----------------

JIRA_BASE_URL = (os.getenv("JIRA_BASE_URL") or "").rstrip("/")
JIRA_EMAIL = os.getenv("JIRA_EMAIL")
JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN")

LOGS_DIR_DEFAULT = str(Path(__file__).with_name("logs"))
LOG_PATHS = os.getenv("LOG_PATHS", f"{LOGS_DIR_DEFAULT}/*.log")

MCP_SERVER_CMD = os.getenv("MCP_SERVER_CMD")
MCP_SERVER_ARGS_JSON = os.getenv("MCP_SERVER_ARGS_JSON")  # JSON list
MCP_CWD = os.getenv("MCP_CWD")
MCP_ENV_JSON = os.getenv("MCP_ENV_JSON")  # JSON dict

# ---------------- Jira helpers ----------------

def _jira_auth_headers() -> Dict[str, str]:
    if not (JIRA_BASE_URL and JIRA_EMAIL and JIRA_API_TOKEN):
        raise RuntimeError("Missing JIRA_BASE_URL, JIRA_EMAIL or JIRA_API_TOKEN")
    token = base64.b64encode(f"{JIRA_EMAIL}:{JIRA_API_TOKEN}".encode()).decode()
    return {
        "Authorization": f"Basic {token}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

def _adf_heading(text: str, level: int = 3) -> Dict[str, Any]:
    return {"type": "heading", "attrs": {"level": level}, "content": [{"type": "text", "text": text}]}

def _adf_text_para(text: str) -> Dict[str, Any]:
    return {"type": "paragraph", "content": [{"type": "text", "text": text}]}

def _adf_code_block(text: str, lang: str = "bash") -> Dict[str, Any]:
    return {
        "type": "codeBlock",
        "attrs": {"language": lang},
        "content": [{"type": "text", "text": text}],
    }

def build_adf_logs_comment(issue_key: str, *, query: str, mode: str, snippets: List[str]) -> Dict[str, Any]:
    """Compact ADF comment with query and sample matches."""
    issue_url = f"{JIRA_BASE_URL}/browse/{issue_key}"
    if not snippets:
        body_text = "(no matches)"
    else:
        body_text = "\n".join(snippets)
    return {
        "type": "doc",
        "version": 1,
        "content": [
            _adf_heading("🤖 Logs query", level=2),
            _adf_text_para(f"Query: {query} | Mode: {mode}"),
            _adf_heading("Matches (sample)"),
            _adf_code_block(body_text, lang="bash"),
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Ticket: "},
                    {"type": "text", "text": issue_url, "marks": [{"type": "link", "attrs": {"href": issue_url}}]},
                ],
            },
        ],
    }

def post_jira_comment(issue_key: str, adf_doc: Dict[str, Any]) -> None:
    url = f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}/comment"
    headers = _jira_auth_headers()
    with httpx.Client(timeout=30) as client:
        r = client.post(url, headers=headers, json={"body": adf_doc})
        r.raise_for_status()

# ---------------- Logs search ----------------

def local_logs_query(
    query: str,
    globs_str: str = LOG_PATHS,
    max_matches: int = 50,
    tail_lines: int = 100,
) -> Dict[str, Any]:
    """Simple local grep-like scan across globbed files."""
    patterns = [g for g in globs_str.split(":") if g]
    paths: List[str] = []
    for pat in patterns:
        paths.extend(glob.glob(pat))
    results = []
    for p in sorted(set(paths)):
        matches = []
        tail = []
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            # matches (limit)
            for ln, line in enumerate(lines, 1):
                if len(matches) >= max_matches:
                    break
                if query.lower() in line.lower():
                    matches.append({"line_no": ln, "line": line.rstrip("\n")})
            # tail sample
            tail = [l.rstrip("\n") for l in lines[-tail_lines:]]
            results.append({"path": p, "matches": matches, "tail": tail})
        except Exception as e:
            results.append({"path": p, "error": str(e)})
    return {"mode": "local", "query": query, "results": results}

async def mcp_logs_query(
    query: str,
    resource_uris: List[str],
    max_matches: int = 50,
    tail_lines: int = 100,
) -> Dict[str, Any]:
    """Read file:// resources via MCP filesystem server."""
    if ClientSession is None or StdioServerParameters is None:
        raise RuntimeError("mcp not installed or import failed")

    args = json.loads(MCP_SERVER_ARGS_JSON) if MCP_SERVER_ARGS_JSON else []
    env = json.loads(MCP_ENV_JSON) if MCP_ENV_JSON else {}
    params = StdioServerParameters(
        command=MCP_SERVER_CMD,
        args=args,
        cwd=MCP_CWD,
        env=env,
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
                lines = text.splitlines()
                for ln, line in enumerate(lines, 1):
                    if len(local_matches) >= max_matches:
                        break
                    if query.lower() in line.lower():
                        local_matches.append({"line_no": ln, "line": line})
                last_lines = lines[-tail_lines:]
                matches.append({"uri": uri, "matches": local_matches})
                tails.append({"uri": uri, "tail": last_lines})
            except Exception as e:
                matches.append({"uri": uri, "error": str(e)})

    return {"mode": "mcp", "query": query, "matches": matches, "tails": tails}

def default_logs_uris() -> List[str]:
    """Build file:// URIs for ./logs/*.log next to this script."""
    d = Path(LOGS_DIR_DEFAULT)
    return [f"file://{p.resolve()}" for p in d.glob("*.log")]

# ---------------- CLI ----------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Search logs and post matches to a Jira ticket.")
    p.add_argument("issue_key", help="Jira issue key (e.g., ECS-8)")
    p.add_argument("query", help="Search string")
    p.add_argument("--mcp", action="store_true", help="Use MCP (falls back to local if unavailable)")
    p.add_argument("--uris-json", help="JSON array of file:// URIs (for MCP mode)")
    p.add_argument("--max", type=int, default=50, help="Max matches per file (default 50)")
    p.add_argument("--tail", type=int, default=100, help="Tail lines per file (default 100)")
    return p.parse_args()

def main() -> None:
    args = parse_args()

    # Decide mode
    used_mcp = False
    data: Dict[str, Any] = {}
    mcp_error: Optional[str] = None

    if args.mcp and MCP_SERVER_CMD:
        try:
            uris = json.loads(args.uris_json) if args.uris_json else default_logs_uris()
            if not isinstance(uris, list):
                raise ValueError("--uris-json must be a JSON array")
            # run MCP (async)
            import asyncio
            data = asyncio.run(mcp_logs_query(args.query, uris, max_matches=args.max, tail_lines=args.tail))
            used_mcp = True
        except Exception as e:
            mcp_error = str(e)

    # Fallback (or chosen mode = local)
    if not used_mcp:
        data = local_logs_query(args.query, globs_str=LOG_PATHS, max_matches=args.max, tail_lines=args.tail)
        if mcp_error:
            data["mcp_error"] = mcp_error

    # Build snippets for Jira comment (limit to ~10 lines)
    snippets: List[str] = []
    if data.get("mode") == "mcp":
        for entry in data.get("matches", []):
            uri = entry.get("uri", "")
            for m in entry.get("matches", [])[:10]:
                snippets.append(f"{uri}:{m.get('line_no')}: {m.get('line')}")
    else:
        for entry in data.get("results", []):
            path = entry.get("path", "")
            for m in entry.get("matches", [])[:10]:
                snippets.append(f"{path}:{m.get('line_no')}: {m.get('line')}")

    # Post to Jira
    adf = build_adf_logs_comment(
        args.issue_key,
        query=args.query,
        mode=data.get("mode", "local"),
        snippets=snippets
    )
    try:
        post_jira_comment(args.issue_key, adf)
        data["jira_comment_posted"] = True
    except Exception as e:
        data["jira_comment_posted"] = False
        data["jira_error"] = str(e)

    # Print JSON result
    print(json.dumps(data, indent=2))

if __name__ == "__main__":
    if not (JIRA_BASE_URL and JIRA_EMAIL and JIRA_API_TOKEN):
        sys.stderr.write("ERROR: Set JIRA_BASE_URL, JIRA_EMAIL, JIRA_API_TOKEN in environment.\n")
        sys.exit(2)
    main()
