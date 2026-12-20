# Wristband fatigue ML. Run from the repo root; `make` alone lists targets.
# Scripts are run with the venv's python, so no `source .venv/bin/activate` needed.

PY     := .venv/bin/python
DATA   := data/fatigueset
CSV    := data/processed/fatigueset_dataset.csv
ULDD   ?=
SUBJ   ?= S2
FS     := analysis/fatigueset
UL     := analysis/uldd

.DEFAULT_GOAL := help
.PHONY: help setup demo test dataset models extras rf validate uldd report all clean

help:  ## List targets
	@grep -E '^[a-z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-10s %s\n", $$1, $$2}'
	@echo "  Variables: ULDD=<dir> (for make uldd), SUBJ=S2 (for make validate)"

setup:  ## Create .venv and install dependencies
	test -d .venv || python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt

demo:  ## Open the demo UI in the browser (Streamlit)
	$(PY) -m streamlit run app/demo_app.py

test:  ## Synthetic and mock-data tests (no real data needed)
	$(PY) tests/smoke_test.py
	$(PY) tests/smoke_test_features.py
	$(PY) tests/test_wesad_loader.py
	$(PY) tests/test_fatigueset_loader.py
	$(PY) tests/test_uldd_loader.py
	$(PY) tests/test_uldd_analysis.py

dataset:  ## Rebuild the 30 s window table from FatigueSet
	$(PY) $(FS)/build_fatigueset_dataset.py $(DATA) $(CSV)

$(CSV):  # built only if missing; `make dataset` forces a rebuild
	$(PY) $(FS)/build_fatigueset_dataset.py $(DATA) $(CSV)

models: $(CSV)  ## Main model scripts (the CSVs the report and demo read)
	$(PY) $(FS)/compare_models.py
	$(PY) $(FS)/session_rise_models.py
	$(PY) $(FS)/session_level_rechecks.py
	$(PY) $(FS)/calibrate_per_user.py
	$(PY) $(FS)/classify_fatigue.py
	$(PY) $(FS)/hrv_ablation.py
	$(PY) $(FS)/recovery_features.py
	$(PY) $(FS)/session_model_comparison.py
	$(PY) $(FS)/power_check.py

extras: $(CSV)  ## Secondary analyses (targets, window length, boosting/TabICL); slow
	$(PY) $(FS)/rt_target.py
	$(PY) $(FS)/performance_targets.py
	$(PY) $(FS)/window_length_check.py $(DATA) data/processed/window_length_datasets
	$(PY) $(FS)/extra_models_check.py

rf: $(CSV)  ## Random forest variants
	for s in train_rf train_rf_baseline_norm train_rf_target_delta train_rf_pruned train_rf_constrained train_rf_tuned; do \
		$(PY) $(FS)/$$s.py || exit 1; done

validate:  ## Real-data checks: WESAD subject SUBJ, FatigueSet 01/01, phase alignment
	$(PY) validation/validate_on_wesad.py $(SUBJ)
	$(PY) validation/validate_on_fatigueset.py $(DATA) 01 01
	$(PY) validation/check_phase_alignment.py

uldd:  ## UL-DD loader check + analysis: make uldd ULDD=<dir>
	@test -n "$(ULDD)" || { echo "Usage: make uldd ULDD=<path to UL-DD>"; exit 1; }
	$(PY) tests/test_uldd_loader.py $(ULDD)
	$(PY) $(UL)/uldd_analysis.py $(ULDD)
	$(PY) $(UL)/uldd_exploratory.py $(ULDD)
	$(PY) $(UL)/uldd_model_comparison.py $(ULDD)
	$(PY) $(UL)/uldd_hrv.py $(ULDD)
	$(PY) $(UL)/uldd_personalization.py $(ULDD)
	$(PY) $(UL)/uldd_accuracy_levers.py $(ULDD)

report:  ## Compile the reports in reports/ -> PDF
	cd reports && for r in ml_models_report drowsiness_report fitbit_protocol_report; do \
		../$(PY) -c "import typst; typst.compile('$$r.typ', output='$$r.pdf')" || exit 1; done

all: test models report  ## Tests, main models, report

clean:  ## Remove caches and leftover mock data (keeps results and the dataset)
	find . -name __pycache__ -type d -prune -not -path './.venv/*' -exec rm -rf {} +
	rm -rf _mock_uldd_analysis catboost_info
