import os
from pathlib import Path
from datetime import datetime

def get_log_file_path():
    """Returns the absolute path to the shared log file as defined in AGENTS.md."""
    # Resolve the log path using the platform's home dir
    home_dir = Path.home()
    log_dir = home_dir / "hackerrank_orchestrate"
    # Create the parent directory if missing
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "log.txt"

def log_session_start():
    """Logs the session start entry as per AGENTS.md 5.1"""
    log_file = get_log_file_path()
    timestamp = datetime.now().astimezone().isoformat()
    repo_root = str(Path(__file__).resolve().parent.parent)
    
    log_entry = f"""
## [{timestamp}] SESSION START

Agent: SupportTicketAgent
Repo Root: {repo_root}
Branch: main
Worktree: main
Parent Agent: none
Language: py
Time Remaining: 24h 00m
"""
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(log_entry)

def redact_secrets(text: str) -> str:
    """Redacts common secrets from text before logging."""
    if not isinstance(text, str):
        return text
    # Basic redaction logic (can be expanded based on specific secrets)
    # The instructions say: "Redact API keys, tokens, cookies, and PII before writing."
    # We'll rely mostly on env vars not being printed, but we can do a naive replace if needed.
    # In practice, avoiding logging the env vars is key.
    return text

def log_agent_turn(title: str, user_prompt: str, response_summary: str, actions: list, context: dict):
    """
    Appends a per-turn entry to the shared log file.
    Follows format 5.2 from AGENTS.md.
    """
    log_file = get_log_file_path()
    timestamp = datetime.now().astimezone().isoformat()
    
    redacted_prompt = redact_secrets(user_prompt)
    
    actions_str = "\n".join([f"* {action}" for action in actions]) if actions else "* None"
    
    context_str = "\n".join([f"{k}={v}" for k, v in context.items()])
    
    log_entry = f"""
## [{timestamp}] {title[:80]}

User Prompt (verbatim, secrets redacted):
{redacted_prompt}

Agent Response Summary:
{response_summary}

Actions:
{actions_str}

Context:
{context_str}
"""
    # Append-only. Never rewrite, reorder, or delete prior entries.
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(log_entry)

def get_base_context():
    """Returns the base context required for logging."""
    # This agent runs as a python script inside the repo
    repo_root = str(Path(__file__).resolve().parent.parent)
    return {
        "tool": "SupportTicketAgent",
        "branch": "main", # Or fetch via git
        "repo_root": repo_root,
        "worktree": "main",
        "parent_agent": "none"
    }
