#!/usr/bin/env bash
# sync-portfolio-stats.sh — Blood Pressure Tracker
# Syncs record/photo counts from the tracker's local data folder to the
# portfolio website (stats.html) over Tailscale SSH, mirroring the Scam
# Defense Dashboard's launch-time stats sync.
# Publishing happens from a fresh worktree of origin/master on the remote —
# never from the remote's main working tree (reworked 2026-12-04).
# The worktree lives under the remote home directory, NEVER /tmp: the
# NUC's /tmp is a 1.9GB tmpfs that fills up, and a full portfolio
# checkout there dies with hundreds of "unable to write file" errors
# (Dec 12, 2026).

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${PROJECT_DIR}/data"
REMOTE_HOST="avanek@100.87.81.52"
REMOTE_REPO="/home/avanek/agy-work/portfolio"

echo "[sync-stats] Blood Pressure Tracker: counting records and photos..."

read -r TOTAL_RECORDS TOTAL_PHOTOS < <(python3 - "$DATA_DIR" <<'PYEOF'
import json, os, sys
data_dir = sys.argv[1]
records = 0
try:
    with open(os.path.join(data_dir, "records.json"), encoding="utf-8") as f:
        d = json.load(f)
    records = len(d) if isinstance(d, list) else len(d.get("records", []))
except Exception:
    records = 0
photos_dir = os.path.join(data_dir, "photos")
try:
    photos = len([n for n in os.listdir(photos_dir) if not n.startswith(".")])
except Exception:
    photos = 0
print(f"{records} {photos}")
PYEOF
)

echo "[sync-stats] Local metrics: ${TOTAL_RECORDS} blood pressure records, ${TOTAL_PHOTOS} monitor photos."

# Check if remote host is reachable via SSH over Tailscale
if ! ssh -o BatchMode=yes -o ConnectTimeout=4 "$REMOTE_HOST" true 2>/dev/null; then
  echo "[sync-stats] Remote host $REMOTE_HOST unreachable via Tailscale SSH. Skipping sync."
  exit 0
fi

echo "[sync-stats] Remote host reachable. Updating stats.html..."

ssh -T "$REMOTE_HOST" bash <<EOF
set -euo pipefail
cd "$REMOTE_REPO"
git fetch --quiet origin master
WT_DIR="/home/avanek/.portfolio-sync-bp-wt"
git worktree remove --force "\$WT_DIR" >/dev/null 2>&1 || rm -rf "\$WT_DIR"
git worktree prune >/dev/null 2>&1 || true
cleanup() { git -C "$REMOTE_REPO" worktree remove --force "\$WT_DIR" >/dev/null 2>&1 || true; }
trap cleanup EXIT
git worktree add --detach "\$WT_DIR" origin/master >/dev/null
cd "\$WT_DIR"

python3 - <<PY
import re

records = "$TOTAL_RECORDS"
sub_text = "${TOTAL_PHOTOS} monitor photos archived"

with open("stats.html", "r", encoding="utf-8") as f:
    content = f.read()

content = re.sub(
    r'(<strong class="telemetry-value" id="stat-bp-records">)[^<]*(</strong>)',
    rf'\g<1>{records}\g<2>',
    content
)
content = re.sub(
    r'(<span class="telemetry-sub" id="stat-bp-sub">)[^<]*(</span>)',
    rf'\g<1>{sub_text}\g<2>',
    content
)

with open("stats.html", "w", encoding="utf-8") as f:
    f.write(content)
PY

if git diff --quiet stats.html; then
  echo "[sync-stats] Remote stats.html is already up-to-date."
else
  git add stats.html
  git commit -m "Update live Blood Pressure telemetry: ${TOTAL_RECORDS} records, ${TOTAL_PHOTOS} photos"
  python3 scripts/build-search-index.py >/dev/null
  if ! git diff --quiet data/search-index.json; then
    git add data/search-index.json
    git commit -m "Rebuild search index after Blood Pressure telemetry sync"
  fi
  if ! git push origin HEAD:master; then
    git fetch --quiet origin master
    git rebase origin/master
    python3 scripts/build-search-index.py >/dev/null
    if ! git diff --quiet data/search-index.json; then
      git add data/search-index.json
      git commit -m "Rebuild search index after Blood Pressure telemetry sync"
    fi
    git push origin HEAD:master
  fi
  echo "[sync-stats] Remote stats.html updated and pushed successfully."
fi
EOF

echo "[sync-stats] Blood Pressure stats sync finished."
