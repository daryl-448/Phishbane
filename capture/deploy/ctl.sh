#!/usr/bin/env bash
# Run the live-capture crawler on its droplet from the dev box.
#   capture/deploy/ctl.sh deploy        copy capture/ to the droplet, provision it, restart the service
#   capture/deploy/ctl.sh status        print the crawler's status JSON
#   capture/deploy/ctl.sh logs [N]      print the last N journal lines (default 100)
#   capture/deploy/ctl.sh once URL [phish|benign]   capture one URL into a separate smoke-test folder
#   capture/deploy/ctl.sh pull          copy captures, feed snapshots, and a task-table copy into data/captures/
# Set LIVECAPTURE_HOST to use another droplet.
set -euo pipefail

HOST=${LIVECAPTURE_HOST:-root@u4.invalid}
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
PY="cd /opt/anti-phish/capture && runuser -u capture -- env PLAYWRIGHT_BROWSERS_PATH=/var/lib/livecapture/ms-playwright /var/lib/livecapture/venv/bin/python -m livecapture"
TRANCO="$ROOT/data/brands/raw/tranco-5eb0b33de1e2.gz" # list GQ9JK, as scripts/build_brands.py fetched it

case ${1:-} in
deploy)
	version=$(git -C "$ROOT" rev-parse HEAD)
	[ -z "$(git -C "$ROOT" status --porcelain -- capture)" ] || version="$version-dirty"
	echo "$version" >"$ROOT/capture/VERSION"
	ssh "$HOST" install -d /opt/anti-phish/capture
	rsync -a --delete --exclude .venv --exclude __pycache__ --exclude .pytest_cache \
		"$ROOT/capture/" "$HOST:/opt/anti-phish/capture/"
	if ! ssh "$HOST" test -f /srv/capture/feeds/tranco/GQ9JK.csv; then
		gzip -dc "$TRANCO" | ssh "$HOST" 'cat >/opt/anti-phish/capture/deploy/tranco-GQ9JK.csv'
	fi
	ssh "$HOST" bash /opt/anti-phish/capture/deploy/setup.sh
	;;
status) ssh "$HOST" "$PY status --data /srv/capture" ;;
logs) ssh "$HOST" journalctl -u livecapture -n "${2:-100}" --no-pager ;;
once)
	ssh "$HOST" "install -d -o capture -g capture /var/lib/livecapture/smoke && $PY once $(printf %q "$2") --data /var/lib/livecapture/smoke --label ${3:-benign}"
	;;
pull)
	mkdir -p "$ROOT/data/captures"
	ssh "$HOST" "python3 -c 'import sqlite3; sqlite3.connect(\"file:/srv/capture/state/tasks.sqlite?mode=ro\", uri=True).backup(sqlite3.connect(\"/root/tasks-pull.sqlite\"))'"
	rsync -a --exclude '.*' --exclude '*.tmp' "$HOST:/srv/capture/captures" "$HOST:/srv/capture/feeds" "$ROOT/data/captures/"
	rsync -a "$HOST:/root/tasks-pull.sqlite" "$ROOT/data/captures/tasks.sqlite"
	;;
*)
	sed -n '2,9p' "$0"
	exit 2
	;;
esac
