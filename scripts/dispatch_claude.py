#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# ///
"""Dispatch and resume headless Claude Code workers in isolated git worktrees."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKTREES_DIR = ROOT / ".claude" / "worktrees"
RUNS_DIR = ROOT / "target" / "claude_runs"
LIVE_LOG = RUNS_DIR / "LIVE.log"
ALLOWED_TOOLS = "Bash,Read,Edit,Write,Glob,Grep"
AUDIT_TOOLS = "Bash,Read,Write,Glob,Grep"


def _fmt_tool(name: str, inp: dict) -> str:
    if name == "Bash":
        cmd = " ".join(str(inp.get("command", "")).split())
        return f"Bash: {cmd[:110]}" + ("..." if len(cmd) > 110 else "")
    if name in ("Read", "Edit", "Write"):
        p = str(inp.get("file_path", inp.get("path", "")))
        try:
            p = str(Path(p).relative_to(ROOT))
        except ValueError:
            pass
        return f"{name} {p}"
    if name in ("Grep", "Glob"):
        pat = inp.get("pattern", "")
        path = inp.get("path", "")
        return f"{name} {pat!r}" + (f" in {path}" if path else "")
    return name


def _extract_progress(ev: dict, turn: int) -> list[str]:
    if ev.get("type") != "assistant":
        return []
    msg = ev.get("message") or {}
    content = msg.get("content") or []
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    lines: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "tool_use":
            summary = _fmt_tool(block.get("name", "?"), block.get("input") or {})
            lines.append(f"[{ts} | t{turn:02d}] {summary}")
        elif btype == "text":
            txt = " ".join(str(block.get("text", "")).split())
            if txt:
                lines.append(f"[{ts} | t{turn:02d}] {txt[:120]}" + ("..." if len(txt) > 120 else ""))
    return lines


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
    allowed_tools: str = ALLOWED_TOOLS,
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
        "--allowedTools", allowed_tools,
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
    env["PATH"] = f"/opt/homebrew/bin:{Path.home() / '.local/bin'}:{env.get('PATH', '')}"
    if shutil.which("sccache", path=env["PATH"]):
        env.setdefault("RUSTC_WRAPPER", "sccache")
    env.setdefault("CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS", "0")

    header = f"[dispatch] branch={branch} worktree={worktree} model={model} effort={effort} resume={resume_id or 'new'}"
    print(header, flush=True)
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
    turn = 0

    with log_path.open("a") as log_f, LIVE_LOG.open("w") as live_f:
        live_f.write(header + "\n")
        live_f.flush()
        for line in proc.stdout:
            log_f.write(line)
            log_f.flush()
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("session_id") and not session_id:
                session_id = ev["session_id"]
                sline = f"[dispatch] session_id={session_id}"
                print(sline, flush=True)
                live_f.write(sline + "\n")
                live_f.flush()
            if ev.get("type") == "assistant":
                turn += 1
                for pline in _extract_progress(ev, turn):
                    print(pline, flush=True)
                    live_f.write(pline + "\n")
                    live_f.flush()
            if ev.get("type") == "result":
                result_text = ev.get("result", "")
                num_turns = ev.get("num_turns")
                cost_usd = ev.get("total_cost_usd")
        done_line = f"[dispatch] done rc={proc.wait()} turns={num_turns} cost=${cost_usd} session_id={session_id}"
        live_f.write(done_line + "\n")
        live_f.flush()

    rc = proc.returncode if proc.returncode is not None else 1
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
    print(done_line, flush=True)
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


def cmd_audit(args: argparse.Namespace) -> int:
    return run_claude(
        worktree=ROOT,
        branch=args.name,
        prompt=read_prompt(args),
        model=args.model,
        effort=args.effort,
        allowed_tools=AUDIT_TOOLS,
    )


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

    p_au = sub.add_parser("audit", help="Run a read-only Claude audit in the main workspace with live progress")
    p_au.add_argument("--name", required=True)
    p_au.add_argument("--model", default="opus")
    p_au.add_argument("--effort", default="high")
    p_au.add_argument("--spec", help="Path to prompt/spec file")
    p_au.add_argument("--prompt", help="Inline prompt text")
    p_au.set_defaults(func=cmd_audit)

    p_cl = sub.add_parser("clean", help="Remove a worker's git worktree")
    p_cl.add_argument("--branch", required=True)
    p_cl.set_defaults(func=cmd_clean)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
