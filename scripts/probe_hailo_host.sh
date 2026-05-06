#!/usr/bin/env bash
set -euo pipefail

echo "== System =="
uname -a || true
if command -v lsb_release >/dev/null 2>&1; then
  lsb_release -a || true
fi

echo
echo "== Python =="
command -v python3 || true
python3 -V || true

echo
echo "== Hailo Tools =="
for cmd in hailo hailortcli hailomz; do
  if command -v "$cmd" >/dev/null 2>&1; then
    echo "$cmd: $(command -v "$cmd")"
    "$cmd" --version || true
  else
    echo "$cmd: MISSING"
  fi
done

echo
echo "== PCIe / USB Devices =="
if command -v lspci >/dev/null 2>&1; then
  lspci | grep -i hailo || true
fi
if command -v lsusb >/dev/null 2>&1; then
  lsusb | grep -i hailo || true
fi

echo
echo "== NVIDIA GPU =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
else
  echo "nvidia-smi: MISSING"
fi

echo
echo "== Kernel Modules =="
if command -v lsmod >/dev/null 2>&1; then
  lsmod | grep -i hailo || true
fi

echo
echo "== Disk / Memory =="
df -h . || true
free -h || true

echo
echo "Probe complete."
