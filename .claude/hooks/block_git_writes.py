"""PreToolUse hook: stop any agent from committing or pushing.

Claude Code runs this before every Bash / PowerShell command and passes the
call as JSON on stdin. If the command would commit, push, or open/merge a pull
request, it exits with code 2, which blocks the command and tells the agent why.
This catches forms that simple permission rules miss, such as
"cd x && git commit", "git -C dir push" or "git -c user.name=x commit".

Commits and pushes are done by the people on the team, by hand.
"""

import json
import re
import sys

# git, then any global options (-C dir, -c key=val, --no-pager, ...), then commit / push
GIT_WRITE = re.compile(
    r"\bgit(?:\.exe)?"
    r"(?:\s+(?:-[Cc]\s+(?:\"[^\"]*\"|'[^']*'|\S+)|--?[\w-]+(?:=\S+)?))*"
    r"\s+(?:commit|push)\b",
    re.IGNORECASE,
)
GH_WRITE = re.compile(r"\bgh(?:\.exe)?\s+pr\s+(?:create|merge)\b", re.IGNORECASE)


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0  # not a tool call we understand: let the normal permission rules decide
    command = (data.get("tool_input") or {}).get("command") or ""
    if GIT_WRITE.search(command) or GH_WRITE.search(command):
        print(
            "Blocked by this project's rules (.claude/settings.json): agents never commit, push, "
            "or create/merge pull requests. Leave the changes in the working tree and tell the "
            "user they are ready to be committed by hand.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
