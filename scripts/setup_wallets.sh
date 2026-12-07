#!/usr/bin/env bash
# Finney Testnet wallet bootstrap (1 coldkey + 5 hotkeys, idempotent).
# Requires PyPI access for bittensor==11.3.8 (bundles btcli v11 natively).
# Do not install legacy bittensor-cli (v9) or bittensor-wallet alongside bittensor==11.3.8.

set -euo pipefail

VENV_DIR=".venv-subnet"
BT_VERSION="11.3.8"
WALLET_NAME="tp_owner"
WALLET_ROOT="${BT_WALLET_PATH:-$HOME/.bittensor/wallets}"
HOTKEYS=(owner_hk validator_hk miner_alns miner_cheat_overlap miner_cheat_dram)

# 1. Detect uv if installed in PATH or standard user locations.
UV_BIN=""
for cand in "$(command -v uv 2>/dev/null || true)" "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    UV_BIN="$cand"
    break
  fi
done

# 2. Create venv if absent (supports uv, python3.11, or system python3).
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "Creating virtual environment at $VENV_DIR..."
  if [[ -n "$UV_BIN" ]]; then
    "$UV_BIN" venv --python 3.11 "$VENV_DIR" 2>/dev/null || "$UV_BIN" venv "$VENV_DIR"
  elif command -v python3.11 >/dev/null 2>&1; then
    python3.11 -m venv "$VENV_DIR"
  else
    python3 -m venv "$VENV_DIR"
  fi
fi

# 3. Ensure pinned bittensor==11.3.8 is installed without legacy bittensor-cli shadowing it.
needs_install=0
if ! "$VENV_DIR/bin/python" -c "import importlib.metadata as m; assert m.version('bittensor') == '${BT_VERSION}'" >/dev/null 2>&1; then
  needs_install=1
fi
if "$VENV_DIR/bin/python" -c "import importlib.metadata as m; m.version('bittensor-cli')" >/dev/null 2>&1; then
  echo "Detected conflicting legacy 'bittensor-cli' (v9); removing before installing bittensor==${BT_VERSION}..."
  needs_install=1
fi
if [[ ! -x "$VENV_DIR/bin/btcli" ]]; then
  needs_install=1
fi

if [[ "$needs_install" -eq 1 ]]; then
  echo "Installing unified Bittensor SDK + native btcli v11 (bittensor==${BT_VERSION})..."
  if [[ -n "$UV_BIN" ]]; then
    "$UV_BIN" pip uninstall --python "$VENV_DIR/bin/python" bittensor-cli bittensor-wallet >/dev/null 2>&1 || true
    "$UV_BIN" pip install --python "$VENV_DIR/bin/python" "bittensor==${BT_VERSION}"
  else
    # Handle pip-less venvs created earlier by `uv venv` without `--seed`
    if [[ ! -x "$VENV_DIR/bin/pip" ]]; then
      echo "Bootstrapping pip inside $VENV_DIR via ensurepip..."
      "$VENV_DIR/bin/python" -m ensurepip --upgrade
    fi
    "$VENV_DIR/bin/python" -m pip install --upgrade pip
    "$VENV_DIR/bin/python" -m pip uninstall -y bittensor-cli bittensor-wallet >/dev/null 2>&1 || true
    "$VENV_DIR/bin/python" -m pip install "bittensor==${BT_VERSION}"
  fi
fi

BTCLI="$VENV_DIR/bin/btcli"
echo "Using btcli: $("$BTCLI" --version 2>&1 | head -n 1)"

echo ""
echo "=== Bootstrapping 1 Coldkey ('$WALLET_NAME') + 5 Hotkeys (Idempotent) ==="
echo "Store your coldkey mnemonic offline. Never commit ~/.bittensor/wallets to git."
echo "(If creating '$WALLET_NAME' for the first time, btcli will prompt for an encryption password.)"
echo ""

# 4. Idempotent coldkey creation (skip if already present).
if [[ -f "$WALLET_ROOT/$WALLET_NAME/coldkey" ]]; then
  echo "[skip] Coldkey '$WALLET_NAME' already exists at $WALLET_ROOT/$WALLET_NAME/coldkey"
else
  "$BTCLI" wallet new-coldkey -w "$WALLET_NAME" --wallet-path "$WALLET_ROOT"
fi

# 5. Idempotent hotkey creation (btcli v11 flags: -w / -H).
for hk in "${HOTKEYS[@]}"; do
  if [[ -f "$WALLET_ROOT/$WALLET_NAME/hotkeys/$hk" ]]; then
    echo "[skip] Hotkey '$hk' already exists at $WALLET_ROOT/$WALLET_NAME/hotkeys/$hk"
  else
    "$BTCLI" wallet new-hotkey -w "$WALLET_NAME" -H "$hk" --wallet-path "$WALLET_ROOT"
  fi
done

echo ""
echo "=== Local Wallets & Finney Testnet SS58 Coldkey Address ==="
"$BTCLI" wallet list --wallet-path "$WALLET_ROOT" || true

if [[ -f "$WALLET_ROOT/$WALLET_NAME/coldkeypub.txt" ]]; then
  "$VENV_DIR/bin/python" - "$WALLET_ROOT/$WALLET_NAME/coldkeypub.txt" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], "r", encoding="utf-8"))
print(f"\n>>> COPY THIS TESTNET SS58 COLDKEY ADDRESS: {data.get('ss58Address', '<missing>')}\n")
PY
fi

echo "=== Optional Testnet Balance Check (requires network access) ==="
"$BTCLI" wallet balance -w "$WALLET_NAME" -n test --wallet-path "$WALLET_ROOT" || true
