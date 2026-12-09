#!/usr/bin/env bash
# Idempotent setup for the daily dividend ETF MA120 monitor cron job.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRIEF="$SCRIPT_DIR/dividend_daily_brief.py"
ENV_FILE="$SCRIPT_DIR/.env"
LOG_FILE="$HOME/dividend_monitor.log"
CRON_TAG="# dividend_daily_brief"

if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 not found on PATH." >&2
  exit 1
fi
PY_BIN="$(command -v python3)"

if ! "$PY_BIN" -c "import requests" >/dev/null 2>&1; then
  echo "requests is missing; installing for the current user..."
  if ! "$PY_BIN" -m pip install --user requests; then
    if ! pip3 install --user requests; then
      echo "ERROR: failed to install requests. Run: pip3 install --user requests" >&2
      exit 1
    fi
  fi
  if ! "$PY_BIN" -c "import requests" >/dev/null 2>&1; then
    echo "ERROR: requests is still not importable after install." >&2
    exit 1
  fi
fi

if [ ! -f "$ENV_FILE" ]; then
  echo "ERROR: $ENV_FILE not found." >&2
  echo "Copy the template and fill in the credentials:" >&2
  echo "  cp \"$SCRIPT_DIR/.env.dividend_monitor.example\" \"$ENV_FILE\"" >&2
  echo "  \$EDITOR \"$ENV_FILE\"" >&2
  exit 1
fi

if ! command -v crontab >/dev/null 2>&1; then
  echo "ERROR: crontab not found; install cron first." >&2
  exit 1
fi

CRON_LINE="0 18 * * 1-5 $PY_BIN '$BRIEF' >> '$LOG_FILE' 2>&1 $CRON_TAG"

existing="$(crontab -l 2>/dev/null || true)"
new_cron="$(printf '%s\n' "$existing" | grep -v -F "$CRON_TAG" || true)"
if [ -n "$new_cron" ]; then
  new_cron="$new_cron"$'\n'"$CRON_LINE"
else
  new_cron="$CRON_LINE"
fi
printf '%s\n' "$new_cron" | crontab -

echo "Installed crontab entry:"
echo "  $CRON_LINE"
echo "Logs: $LOG_FILE"
