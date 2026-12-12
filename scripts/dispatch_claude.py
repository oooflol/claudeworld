#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# ///
"""Dispatch and resume headless Claude Code workers in isolated git worktrees."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKTREES_DIR = ROOT / ".claude" / "worktrees"
RUNS_DIR = ROOT / "target" / "claude_runs"
ALLOWED_TOOLS = "Bash,Read,Edit,Write,Glob,Grep"


def safe_name(branch: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", branch).strip("-")


def read_prompt(args: argparse.Namespace) -> str:
    if args.spec:
        return Path(args.spec).read_text()
    if args.prompt:
        return args.prompt
    if not sys.stdin.isatty():
        return sys.stdin.read()
    sys.exit("Provide --spec <file>, --prompt <text>, or pipe prompt via stdin.")


def ensure_worktree(branch: str, base: str) -> Path:
    wt = WORKTREES_DIR / f"cw-{safe_name(branch)}"
    if wt.exists():
        return wt
    WORKTREES_DIR.mkdir(parents=True, exist_ok=True)
    exists = subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
        cwd=ROOT,
    ).returncode == 0
    cmd = ["git", "worktree", "add", str(wt), branch] if exists else [
        "git", "worktree", "add", "-b", branch, str(wt), base,
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    return wt


def run_claude(
    *,
    worktree: Path,
    branch: str,
    prompt: str,
    model: str,
    effort: str,
    resume_id: str | None = None,
) -> int:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tag = safe_name(branch)
    log_path = RUNS_DIR / f"{tag}.jsonl"
    meta_path = RUNS_DIR / f"{tag}.json"

    cmd = [
        "claude", "-p",
        "--output-format", "stream-json",
        "--verbose",
        "--permission-mode", "acceptEdits",
        "--allowedTools", ALLOWED_TOOLS,
        "--strict-mcp-config",
        "--mcp-config", '{"mcpServers":{}}',
    ]
    if resume_id:
        cmd += ["--resume", resume_id]
    else:
        cmd += ["--model", model, "--effort", effort, "--name", f"cw:{branch}"]

    if sys.platform == "darwin":
        cmd = ["caffeinate", "-i", "--", *cmd]

    env = os.environ.copy()
    env.pop("CARGO_TARGET_DIR", None)  # Each worktree keeps its own target/

    print(f"[dispatch] branch={branch} worktree={worktree} model={model} resume={resume_id or 'new'}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=worktree,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write(prompt)
    proc.stdin.close()

    session_id = resume_id
    result_text = ""
    num_turns = None
    cost_usd = None

    with log_path.open("a") as log_f:
        for line in proc.stdout:
            log_f.write(line)
            log_f.flush()
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("session_id") and not session_id:
                session_id = ev["session_id"]
                print(f"[dispatch] session_id={session_id}", flush=True)
            if ev.get("type") == "result":
                result_text = ev.get("result", "")
                num_turns = ev.get("num_turns")
                cost_usd = ev.get("total_cost_usd")

    rc = proc.wait()
    meta = {
        "branch": branch,
        "worktree": str(worktree),
        "model": model,
        "effort": effort,
        "session_id": session_id,
        "exit_code": rc,
        "num_turns": num_turns,
        "total_cost_usd": cost_usd,
        "log": str(log_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[dispatch] done rc={rc} turns={num_turns} cost=${cost_usd} session_id={session_id}", flush=True)
    if result_text:
        print("\n--- Worker Summary ---\n" + result_text, flush=True)
    return rc


def cmd_run(args: argparse.Namespace) -> int:
    wt = ensure_worktree(args.branch, args.base)
    return run_claude(
        worktree=wt,
        branch=args.branch,
        prompt=read_prompt(args),
        model=args.model,
        effort=args.effort,
    )


def cmd_resume(args: argparse.Namespace) -> int:
    meta_path = RUNS_DIR / f"{safe_name(args.branch)}.json"
    if not meta_path.exists():
        sys.exit(f"No recorded run for branch {args.branch!r} ({meta_path})")
    meta = json.loads(meta_path.read_text())
    return run_claude(
        worktree=Path(meta["worktree"]),
        branch=args.branch,
        prompt=read_prompt(args),
        model=meta.get("model", "sonnet"),
        effort=meta.get("effort", "medium"),
        resume_id=meta["session_id"],
    )


def cmd_status(_: argparse.Namespace) -> int:
    if not RUNS_DIR.exists():
        print("No runs recorded.")
        return 0
    for p in sorted(RUNS_DIR.glob("*.json")):
        m = json.loads(p.read_text())
        print(f"{m['branch']:24} rc={m['exit_code']} turns={m['num_turns']} session={m['session_id']} wt={m['worktree']}")
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    wt = WORKTREES_DIR / f"cw-{safe_name(args.branch)}"
    if wt.exists():
        subprocess.run(["git", "worktree", "remove", str(wt)], cwd=ROOT, check=True)
        print(f"Removed worktree {wt}")
    else:
        print(f"Worktree does not exist: {wt}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Start a Claude worker in a branch worktree")
    p_run.add_argument("--branch", required=True)
    p_run.add_argument("--base", default="main")
    p_run.add_argument("--model", default="sonnet")
    p_run.add_argument("--effort", default="medium")
    p_run.add_argument("--spec", help="Path to prompt/spec file")
    p_run.add_argument("--prompt", help="Inline prompt text")
    p_run.set_defaults(func=cmd_run)

    p_res = sub.add_parser("resume", help="Resume a worker with follow-up/review feedback")
    p_res.add_argument("--branch", required=True)
    p_res.add_argument("--spec", help="Path to feedback file")
    p_res.add_argument("--prompt", help="Inline feedback text")
    p_res.set_defaults(func=cmd_resume)

    p_st = sub.add_parser("status", help="List recorded Claude worker runs")
    p_st.set_defaults(func=cmd_status)

    p_cl = sub.add_parser("clean", help="Remove a worker's git worktree")
    p_cl.add_argument("--branch", required=True)
    p_cl.set_defaults(func=cmd_clean)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
