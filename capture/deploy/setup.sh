#!/usr/bin/env bash
# Provision a capture droplet for a target and restart the crawler. Run as root on the droplet as
# `setup.sh <target>`, which ctl.sh deploy does. Every step checks what already exists, so a second run changes nothing
# but the code, the target, and the service.
set -euo pipefail

CODE=/opt/anti-phish/capture
TARGET=${1:-}
if [[ ! $TARGET =~ ^[A-Za-z0-9_-]+$ || ! -f $CODE/deploy/$TARGET.env ]]; then
	echo "usage: setup.sh <target>, with a target file in $CODE/deploy" >&2
	exit 2
fi
# shellcheck source=/dev/null
source "$CODE/deploy/$TARGET.env"
DATA=$LIVECAPTURE_DATA
# The unit may write only under /srv/capture and the capture user's home.
[[ $DATA == /srv/capture || $DATA == /srv/capture/* ]] || { echo "setup.sh: $DATA is not under /srv/capture" >&2; exit 1; }
HOME_DIR=/var/lib/livecapture
# The virtual environment and the browser belong to root, so a browser escape running as capture cannot change them.
ENVS=(UV_PROJECT_ENVIRONMENT=/opt/anti-phish/venv UV_PYTHON_DOWNLOADS=never PLAYWRIGHT_BROWSERS_PATH=/opt/anti-phish/ms-playwright)

# 2 GB of swap, because one Chromium page can need more than the 1 GB of RAM.
if ! swapon --show=NAME --noheadings | grep -qx /swapfile; then
	if [ ! -f /swapfile ]; then
		fallocate -l 2G /swapfile
		chmod 600 /swapfile
		mkswap /swapfile
	fi
	swapon /swapfile
fi
grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >>/etc/fstab
echo 'vm.swappiness=10' >/etc/sysctl.d/90-livecapture.conf
sysctl -q --load /etc/sysctl.d/90-livecapture.conf

# Cap the journal so crawler logs cannot fill the disk.
mkdir -p /etc/systemd/journald.conf.d
printf '[Journal]\nSystemMaxUse=200M\n' >/etc/systemd/journald.conf.d/livecapture.conf
systemctl restart systemd-journald

if [ ! -x /usr/local/bin/uv ]; then
	curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
fi

id capture >/dev/null 2>&1 || useradd --system --home-dir "$HOME_DIR" --create-home --shell /usr/sbin/nologin capture
install -d -o capture -g capture "$HOME_DIR" /srv/capture "$DATA" "$DATA/feeds" "$DATA/feeds/tranco"

# unattended-upgrades can hold the dpkg lock on a fresh droplet. apt-get, here and in playwright install-deps, waits
# for it up to 10 minutes instead of failing.
echo 'DPkg::Lock::Timeout "600";' >/etc/apt/apt.conf.d/90livecapture-lock

# Playwright's bundled Node needs libatomic, which the minimal Ubuntu image lacks. A fresh droplet's package lists can
# be empty or stale.
if ! dpkg -s libatomic1 >/dev/null 2>&1; then
	apt-get update -q
	DEBIAN_FRONTEND=noninteractive apt-get install -y -q libatomic1
fi

env "${ENVS[@]}" /usr/local/bin/uv sync --frozen --no-dev --project "$CODE"
env "${ENVS[@]}" DEBIAN_FRONTEND=noninteractive /opt/anti-phish/venv/bin/playwright install-deps chromium
env "${ENVS[@]}" /opt/anti-phish/venv/bin/playwright install --no-shell chromium
# Earlier deploys kept these in the capture user's home.
rm -rf "$HOME_DIR/venv" "$HOME_DIR/ms-playwright" "$HOME_DIR/uv-cache"

# Ubuntu 24.04 blocks unprivileged user namespaces, which the Chromium sandbox needs. Allow them for the
# Playwright Chromium binary only, as Ubuntu's own /etc/apparmor.d/chrome does for Google Chrome.
cat >/etc/apparmor.d/livecapture-chrome <<PROFILE
abi <abi/4.0>,
include <tunables/global>

profile livecapture-chrome /opt/anti-phish/ms-playwright/chromium-*/chrome-linux*/chrome flags=(unconfined) {
  userns,
  include if exists <local/livecapture-chrome>
}
PROFILE
apparmor_parser -r /etc/apparmor.d/livecapture-chrome

if [ -f "$CODE/deploy/tranco-GQ9JK.csv" ] && [ ! -f "$DATA/feeds/tranco/GQ9JK.csv" ]; then
	install -o capture -g capture -m 644 "$CODE/deploy/tranco-GQ9JK.csv" "$DATA/feeds/tranco/GQ9JK.csv"
fi
rm -f "$CODE/deploy/tranco-GQ9JK.csv"

install -d -m 700 /etc/livecapture
install -m 644 "$CODE/deploy/$TARGET.env" /etc/livecapture/run.env
install -m 644 "$CODE/deploy/livecapture.service" /etc/systemd/system/livecapture.service
systemctl daemon-reload
systemctl enable livecapture.service
systemctl restart livecapture.service
systemctl --no-pager --lines=0 status livecapture.service
