.PHONY: test benchmark verify-pte wallets lint-scripts

# Use .venv-subnet if present, otherwise fall back to system python3.
PYTHON ?= $(shell [ -x .venv-subnet/bin/python ] && echo .venv-subnet/bin/python || command -v python3)

test:
	$(PYTHON) -m unittest discover -s tests -v

benchmark:
	$(PYTHON) -m unittest tests.test_core_and_adversarial.TestTensorPlanCore.test_01_empirical_headroom_and_verifier_speed -v

lint-scripts:
	bash -n scripts/setup_wallets.sh
	$(PYTHON) -m py_compile tensorplan/*.py scripts/verify_pte_poc.py tests/test_core_and_adversarial.py

verify-pte:
	mkdir -p artifacts
	docker build -f Dockerfile.executorch -t tensorplan-et .
	docker run --rm -v "$$(pwd)/artifacts:/workspace/artifacts" tensorplan-et

wallets:
	chmod +x scripts/setup_wallets.sh
	./scripts/setup_wallets.sh
