# Run from anywhere:  make -C ai_models smoke      (uses ai_models/.venv if present)
PY := $(shell test -x $(CURDIR)/.venv/bin/python && echo $(CURDIR)/.venv/bin/python || echo python3)
ROOT := $(abspath $(CURDIR)/..)
RUN := cd $(ROOT) && $(PY) -m
SYM ?= BTCUSDT
START ?= 2023-06-01
END ?= 2023-07-30
CFG ?= btc_l1_default.yaml
NAME ?= quoteo-btc-v1
MODEL ?= quoteo-smoke-v0

.PHONY: news news-verify venv smoke skill data-one data train-all ladder serve-check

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

data-one:                   ## one real day (about 155 MB download for BTCUSDT) to verify the downloader and converter
	$(RUN) ai_models.data.download_binance --symbol $(SYM) --start 2023-06-01 --end 2023-06-01
	$(RUN) ai_models.data.convert_binance --symbol $(SYM) --start 2023-06-01 --end 2023-06-01

data:                       ## real data for the configured window (BTC 60 days is roughly 6 GB of zips; they are deleted after conversion)
	$(RUN) ai_models.data.download_binance --symbol $(SYM) --start $(START) --end $(END)
	$(RUN) ai_models.data.convert_binance --symbol $(SYM) --start $(START) --end $(END) --delete-raw

train-all:                  ## real-data pipeline (replay data must exist): hours on CPU, see README for runtimes
	$(RUN) ai_models.train.run_pipeline --config $(CFG) --skip data --name $(NAME)

ladder:                     ## experiment ladder E1..E5 on the configured data
	$(RUN) ai_models.train.run_pipeline --config $(CFG) --only ladder --ladder E1,E1a,E1b,E2,E2p,E3,E3b,E4,E5

serve-check:                ## latency / bounds / determinism of an exported model:  make -C ai_models serve-check MODEL=quoteo-smoke-v0
	$(RUN) ai_models.serving.selfcheck --model-dir $(ROOT)/artifacts/models/$(MODEL) --synthetic-state
