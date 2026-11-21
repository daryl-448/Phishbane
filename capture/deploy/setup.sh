#!/usr/bin/env bash
# Provision the capture droplet and restart the crawler. Run as root on the droplet; ctl.sh deploy calls it.
# Every step checks what already exists, so a second run changes nothing but the code and the service.
set -euo pipefail

CODE=/opt/anti-phish/capture
DATA=/srv/capture
HOME_DIR=/var/lib/livecapture
ENVS=(UV_PROJECT_ENVIRONMENT="$HOME_DIR/venv" UV_CACHE_DIR="$HOME_DIR/uv-cache" UV_PYTHON_DOWNLOADS=never
	PLAYWRIGHT_BROWSERS_PATH="$HOME_DIR/ms-playwright")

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
install -d -o capture -g capture "$HOME_DIR" "$DATA" "$DATA/feeds" "$DATA/feeds/tranco"

# Playwright's bundled Node needs libatomic, which the minimal Ubuntu image lacks.
dpkg -s libatomic1 >/dev/null 2>&1 || DEBIAN_FRONTEND=noninteractive apt-get install -y -q libatomic1

# The code stays owned by root, so a compromised browser running as capture cannot change it.
runuser -u capture -- env "${ENVS[@]}" /usr/local/bin/uv sync --frozen --no-dev --project "$CODE"
env "${ENVS[@]}" DEBIAN_FRONTEND=noninteractive "$HOME_DIR/venv/bin/playwright" install-deps chromium
runuser -u capture -- env "${ENVS[@]}" "$HOME_DIR/venv/bin/playwright" install --no-shell chromium

# Ubuntu 24.04 blocks unprivileged user namespaces, which the Chromium sandbox needs. Allow them for the
# Playwright Chromium binary only, as Ubuntu's own /etc/apparmor.d/chrome does for Google Chrome.
cat >/etc/apparmor.d/livecapture-chrome <<PROFILE
abi <abi/4.0>,
include <tunables/global>

profile livecapture-chrome $HOME_DIR/ms-playwright/chromium-*/chrome-linux*/chrome flags=(unconfined) {
  userns,
  include if exists <local/livecapture-chrome>
}
PROFILE
apparmor_parser -r /etc/apparmor.d/livecapture-chrome

if [ -f "$CODE/deploy/tranco-GQ9JK.csv" ] && [ ! -f "$DATA/feeds/tranco/GQ9JK.csv" ]; then
	install -o capture -g capture -m 644 "$CODE/deploy/tranco-GQ9JK.csv" "$DATA/feeds/tranco/GQ9JK.csv"
fi
rm -f "$CODE/deploy/tranco-GQ9JK.csv"

install -m 644 "$CODE/deploy/livecapture.service" /etc/systemd/system/livecapture.service
systemctl daemon-reload
systemctl enable livecapture.service
systemctl restart livecapture.service
systemctl --no-pager --lines=0 status livecapture.service
