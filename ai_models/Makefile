# Run from anywhere:  make -C ai_models smoke      (uses ai_models/.venv if present)
PY := $(shell test -x $(CURDIR)/.venv/bin/python && echo $(CURDIR)/.venv/bin/python || echo python3)
ROOT := $(abspath $(CURDIR)/..)
RUN := cd $(ROOT) && $(PY) -m
SYM ?= BTCUSDT
START ?= 2023-06-01
END ?= 2023-06-22
CFG ?= btc_bybit_default.yaml
# CFGX is merged over CFG (default = the 3-day budget); run `make train-all CFGX=` for the full default config
CFGX ?= bybit_3day.yaml
NAME ?= quoteo-btc-v1
MODEL ?= quoteo-smoke-v0

.PHONY: fee-sweep news news-verify venv smoke skill data-one data data-check train-all ladder serve-check

venv:
	cd $(CURDIR) && uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
	@echo "macOS without libomp? run: scripts/fix_macos_libomp.sh   (or: brew install libomp)"

smoke:                      ## full pipeline on SYNTHETIC data (about 2 min on a laptop); exports artifacts/models/quoteo-smoke-v0
	$(RUN) ai_models.train.run_pipeline --config fast_smoke.yaml --name quoteo-smoke-v0

skill:                      ## SYNTHETIC 'does a correct pipeline learn?' run (about 6 min precompute + 13 min policies); results in README section 8
	$(RUN) ai_models.train.run_pipeline --config synthetic_skill.yaml --name quoteo-synth-skill --out-models $(ROOT)/ai_models/storage/exports

news:                       ## REQUIRED news data: needs `huggingface-cli login` first (about 31 MB); then run `make news-verify` to confirm window coverage
	$(RUN) ai_models.data.download_news hf --subset yahoo_finance_felixdrinkall
	$(RUN) ai_models.data.download_news prepare-hf --start $(START) --end $(END)
	$(RUN) ai_models.data.download_news verify --start $(START) --end $(END)

news-verify:                ## per-day counts + hour histogram; exits non-zero if any day in START..END has < 20 headlines
	$(RUN) ai_models.data.download_news verify --start $(START) --end $(END)

data-one:                   ## one real Bybit day (BTCUSDT ob500 book zip + trades, a few hundred MB) to verify downloader + converter (about 15 s/day to convert)
	$(RUN) ai_models.data.download_bybit --symbol $(SYM) --start 2023-06-01 --end 2023-06-01
	$(RUN) ai_models.data.convert_bybit --symbol $(SYM) --start 2023-06-01 --end 2023-06-01 --backend-out $(ROOT)/artifacts/replay

data:                       ## Bybit data for START..END (raw zips are deleted after conversion); default 3-day budget window: make data START=2023-06-01 END=2023-06-22
	$(RUN) ai_models.data.download_bybit --symbol $(SYM) --start $(START) --end $(END)
	$(RUN) ai_models.data.convert_bybit --symbol $(SYM) --start $(START) --end $(END) --backend-out $(ROOT)/artifacts/replay --delete-raw

data-check:                 ## audit the converted replay + feature schema (exits non-zero on failures)
	$(RUN) ai_models.data.audit --config $(CFG) $(CFGX)

train-all:                  ## real-data pipeline (replay data must exist): hours on CPU, see README for runtimes
	$(RUN) ai_models.train.run_pipeline --config $(CFG) $(CFGX) --skip data --name $(NAME)

ladder:                     ## experiment ladder (E0 rules are evaluated by run_ladder itself; trains E1..E5 + E2p placebo) on the configured data
	$(RUN) ai_models.train.run_pipeline --config $(CFG) $(CFGX) --only ladder --ladder E1,E2,E2p,E3,E4,E5 --ladder-seeds 0,1,2 --ladder-multiseed E1,E4,E5

serve-check:                ## latency / bounds / determinism of an exported model:  make -C ai_models serve-check MODEL=quoteo-smoke-v0
	$(RUN) ai_models.serving.selfcheck --model-dir $(ROOT)/artifacts/models/$(MODEL) --synthetic-state

# Fee sensitivity. Fee (env.fee_bp, bp of filled notional) is applied in the env reward/equity, so the same trained policies are
# re-evaluated on TEST at each fee; rule experts reuse the fee-0 tuned params. Results: storage/runs/<run>/eval_fee<X>/report.md
# Needs a finished `make train-all` (policy_scratch/finetune/pretrained dirs). Bybit VIP0 maker is 2 bp (UNVERIFIED); sweep 0,1,2.
# Override the fee list:  make fee-sweep FEES="0 0.5 1 2"
FEES ?= 0 1 2
fee-sweep:
	@for f in $(FEES); do \
	  echo "== maker fee $$f bp"; \
	  $(RUN) ai_models.evaluate.run_ladder --config $(CFG) $(CFGX) --skip-tune --set env.fee_bp=$$f --out-tag fee$$f \
	    --policies scratch=policy_scratch finetune=policy_finetune pretrained=policy_pretrained || exit 1; \
	done
