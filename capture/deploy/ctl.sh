#!/usr/bin/env bash
# Run the live-capture crawler on a droplet from the dev box. A target is capture/deploy/<target>.env.
#   capture/deploy/ctl.sh <target> deploy        copy capture/ to the droplet, provision it, restart the service
#   capture/deploy/ctl.sh <target> status        print the crawler's status JSON
#   capture/deploy/ctl.sh <target> logs [N]      print the last N journal lines (default 100)
#   capture/deploy/ctl.sh <target> once URL [phish|benign]   capture one URL into a separate smoke-test folder
#   capture/deploy/ctl.sh <target> pull          copy captures, feed snapshots, and a task-table copy into CTL_PULL
# A target file sets CTL_HOST, CTL_PULL (relative to the repo), optionally CTL_FROZEN_UNTIL (no deploy or once before
# this UTC time), and LIVECAPTURE_DATA and LIVECAPTURE_ARGS, which the systemd unit reads on the droplet.
set -euo pipefail

usage() {
	sed -n '2,9p' "$0"
	exit 2
}

DEPLOY=$(dirname "$0")
target=${1:-}
[[ $target =~ ^[A-Za-z0-9_-]+$ && -f $DEPLOY/$target.env ]] || usage
shift
# A value from the operator's shell must not stand in for one that the target file leaves out.
unset CTL_HOST CTL_PULL CTL_FROZEN_UNTIL LIVECAPTURE_DATA LIVECAPTURE_ARGS
# shellcheck source=/dev/null
source "$DEPLOY/$target.env"
HOST=$CTL_HOST
DATA=$LIVECAPTURE_DATA
ROOT=$(git -C "$DEPLOY" rev-parse --show-toplevel)
PY="cd /opt/anti-phish/capture && runuser -u capture -- env PLAYWRIGHT_BROWSERS_PATH=/opt/anti-phish/ms-playwright /opt/anti-phish/venv/bin/python -m livecapture"
TRANCO="$ROOT/data/brands/raw/tranco-5eb0b33de1e2.gz" # list GQ9JK, as scripts/build_brands.py fetched it

# once starts a second Chromium next to the crawler, which a 1 GB droplet may not hold.
if [[ ${1:-} == deploy || ${1:-} == once ]] && [ -n "${CTL_FROZEN_UNTIL:-}" ]; then
	frozen_until=$(date -u -d "$CTL_FROZEN_UNTIL" +%s) # a time that date cannot read stops the command here
	if [ "$(date -u +%s)" -lt "$frozen_until" ]; then
		echo "ctl.sh: $target runs no $1 before $CTL_FROZEN_UNTIL" >&2
		exit 1
	fi
fi

case ${1:-} in
deploy)
	key=
	if [[ $LIVECAPTURE_ARGS == *chainpatrol* ]]; then
		# A trace, as under bash -x, would print the key, so it stays off from here on.
		{ set +x; } 2>/dev/null
		# Read from the line, not by sourcing .env, so nothing else in the file runs or is set. The value ends at the
		# first whitespace or `#`, so a quoted value with a space in it is not read whole.
		key=$(sed -En 's/^(export[[:space:]]+)?CHAIN_PATROL_API=[[:space:]]*([^[:space:]#]*).*/\2/p' "$ROOT/.env" 2>/dev/null |
			tr -d '"'\''\r' | tail -n 1) || true
		if [ -z "$key" ]; then
			echo "ctl.sh: $target runs the chainpatrol feed, and $ROOT/.env sets no CHAIN_PATROL_API" >&2
			exit 1
		fi
	fi
	version=$(git -C "$ROOT" rev-parse HEAD)
	[ -z "$(git -C "$ROOT" status --porcelain -- capture)" ] || version="$version-dirty"
	echo "$version" >"$ROOT/capture/VERSION"
	ssh "$HOST" install -d /opt/anti-phish/capture
	rsync -a --delete --exclude .venv --exclude __pycache__ --exclude .pytest_cache \
		"$ROOT/capture/" "$HOST:/opt/anti-phish/capture/"
	benign=
	[[ $LIVECAPTURE_ARGS =~ --benign[=[:space:]]+([^[:space:]]*) ]] && benign=${BASH_REMATCH[1]}
	if [[ ,$benign, == *,tranco,* ]] && ! ssh "$HOST" test -f "$DATA/feeds/tranco/GQ9JK.csv"; then
		gzip -dc "$TRANCO" | ssh "$HOST" 'cat >/opt/anti-phish/capture/deploy/tranco-GQ9JK.csv'
	fi
	if [ -n "$key" ]; then
		# printf is a builtin and the key goes through ssh's stdin, so it is on no command line here or on the droplet.
		printf 'CHAIN_PATROL_API=%s\n' "$key" |
			ssh "$HOST" 'umask 077 && install -d -m 700 /etc/livecapture && cat >/etc/livecapture/secrets.env && chmod 600 /etc/livecapture/secrets.env'
	else
		ssh "$HOST" rm -f /etc/livecapture/secrets.env
	fi
	ssh "$HOST" bash /opt/anti-phish/capture/deploy/setup.sh "$target"
	;;
status) ssh "$HOST" "$PY status --data $DATA" ;;
logs)
	lines=${2:-100}
	[[ $lines =~ ^[0-9]+$ ]] || usage
	ssh "$HOST" journalctl -u livecapture -n "$lines" --no-pager
	;;
once)
	label=${3:-benign}
	[[ -n ${2:-} && ($label == phish || $label == benign) ]] || usage
	ssh "$HOST" "install -d -o capture -g capture /var/lib/livecapture/smoke && $PY once $(printf %q "$2") --data /var/lib/livecapture/smoke --label $label"
	;;
pull)
	dest="$ROOT/$CTL_PULL"
	mkdir -p "$dest"
	ssh "$HOST" "python3 -c 'import sqlite3; sqlite3.connect(\"file:$DATA/state/tasks.sqlite?mode=ro\", uri=True).backup(sqlite3.connect(\"/root/tasks-pull.sqlite\"))'"
	rsync -a --exclude '.*' --exclude '*.tmp' "$HOST:$DATA/captures" "$HOST:$DATA/feeds" "$dest/"
	rsync -a "$HOST:/root/tasks-pull.sqlite" "$dest/tasks.sqlite"
	;;
*) usage ;;
esac
