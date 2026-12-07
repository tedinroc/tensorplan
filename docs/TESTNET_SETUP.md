# Finney Testnet Setup (`bittensor==11.3.8`)

This guide covers local wallet creation, Testnet TAO funding, and subnet registration on Bittensor Finney Testnet using `bittensor==11.3.8` (which bundles `btcli` v11 natively). Do not install legacy `bittensor-cli` (v9) or `bittensor-wallet` in the same virtual environment.

## 1. Create Local Testnet Wallets

From the repository root:

```bash
make wallets
```

This creates `.venv-subnet` with `bittensor==11.3.8` and idempotently initializes one coldkey (`tp_owner`) plus five hotkeys (`owner_hk`, `validator_hk`, `miner_alns`, `miner_cheat_overlap`, `miner_cheat_dram`) under `${BT_WALLET_PATH:-$HOME/.bittensor/wallets}`. Copy the printed SS58 coldkey address (`5...`) and back up the mnemonic offline.

## 2. Obtain Finney Testnet TAO

- **Taoswap Testnet Faucet:** https://taoswap.org/testnet-faucet (referenced by the Bittensor Discord FAQ; requires `0.1` Mainnet TAO or assistance via the Taoswap Discord linked in the faucet footer).
- **Hackathon Channels:** If participating in the 2026 Bittensor Global Hackathon, request test TAO through the official HackQuest Telegram group with your SS58 coldkey address.

## 3. Register and Activate the Subnet (`btcli` v11)

```bash
.venv-subnet/bin/btcli wallet balance -w tp_owner -n test
.venv-subnet/bin/btcli query subnet-registration-cost -n test --json
.venv-subnet/bin/btcli tx register-subnet --dry-run -w tp_owner -H owner_hk -n test
.venv-subnet/bin/btcli tx register-subnet -w tp_owner -H owner_hk -n test

# Newly registered v11 subnets start inactive until start-call is submitted:
.venv-subnet/bin/btcli tx start-call --netuid <NETUID> -w tp_owner -n test
```

Recommended initial hyperparameters: `min_allowed_weights = 1`, `max_weight_limit = 65535`, `tempo = 360`, and Etao owner cut `0-5%`.
