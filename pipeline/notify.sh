#!/usr/bin/env bash
# notify.sh: the single notification entry point of the lesson pipeline.
#
# Usage:
#   pipeline/notify.sh "<blocker>" "<what the author needs to do>"
#
# Appends one line to $LS_BLOCKERS_FILE:
#   YYYY-MM-DD HH:MM | <blocker> | <action>
# Default file: <main checkout>/.gstack/BLOCKERS.md (the main checkout is found
# through `git rev-parse --git-common-dir`, so this works inside worktrees too).
# Newlines in the arguments become spaces and "|" becomes "/" so one call is
# always exactly one well formed line.
#
# When LS_NOTIFY_URL is set, also POSTs {"time", "blocker", "action"} as JSON
# with curl. A failed POST only prints a warning.
#
# Exit codes:
#   0  line appended (POST failures do not change this)
#   1  the blockers file could not be written or located
#   2  usage error (need exactly two arguments)
set -u

if [ "$#" -ne 2 ]; then
  echo "usage: notify.sh \"<blocker>\" \"<what the author needs to do>\"" >&2
  exit 2
fi

clean() {
  printf '%s' "$1" | tr '\r\n|' '  /'
}

blocker="$(clean "$1")"
action="$(clean "$2")"
now="$(date '+%Y-%m-%d %H:%M')"

file="${LS_BLOCKERS_FILE:-}"
if [ -z "$file" ]; then
  common="$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" || {
    echo "notify.sh: not in a git checkout and LS_BLOCKERS_FILE is not set" >&2
    exit 1
  }
  file="$(dirname "$common")/.gstack/BLOCKERS.md"
fi

mkdir -p "$(dirname "$file")" || exit 1
printf '%s | %s | %s\n' "$now" "$blocker" "$action" >> "$file" || {
  echo "notify.sh: cannot append to $file" >&2
  exit 1
}

if [ -n "${LS_NOTIFY_URL:-}" ]; then
  payload="$(python3 -c 'import json, sys; print(json.dumps({"time": sys.argv[1], "blocker": sys.argv[2], "action": sys.argv[3]}, ensure_ascii=False))' "$now" "$blocker" "$action")"
  if ! curl -fsS -m 10 -X POST -H 'Content-Type: application/json' --data-binary "$payload" "$LS_NOTIFY_URL" >/dev/null; then
    echo "notify.sh: warning: POST to LS_NOTIFY_URL failed; the line was still appended" >&2
  fi
fi

exit 0
