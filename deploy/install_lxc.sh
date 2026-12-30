#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip ffmpeg curl ca-certificates >/dev/null

if ! id -u l2skd >/dev/null 2>&1; then
  useradd --system --home-dir /opt/l2skd-router --shell /usr/sbin/nologin l2skd
fi

mkdir -p /opt/l2skd-router/data
chown -R l2skd:l2skd /opt/l2skd-router
chmod 700 /opt/l2skd-router/data
if compgen -G "/opt/l2skd-router/data/*.db*" >/dev/null; then
  chmod 600 /opt/l2skd-router/data/*.db*
fi

if [ ! -d /opt/l2skd-router/.venv ]; then
  python3 -m venv /opt/l2skd-router/.venv
fi

/opt/l2skd-router/.venv/bin/pip install --upgrade pip -q
/opt/l2skd-router/.venv/bin/pip install -r /opt/l2skd-router/requirements.txt -q

cp /opt/l2skd-router/deploy/l2skd-router.service /etc/systemd/system/l2skd-router.service
systemctl daemon-reload
systemctl enable l2skd-router

if [ -f /opt/l2skd-router/.env ]; then
  chown l2skd:l2skd /opt/l2skd-router/.env
  chmod 600 /opt/l2skd-router/.env
  systemctl restart l2skd-router
fi
