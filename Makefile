CONTAINER ?= icp
RUN = docker exec -w /icp-milestone-3 -e PYTHONPATH=. $(CONTAINER)

help:
	@echo "make m3        regenerates everything from T1-T3"
	@echo "make t1        T1 drift sweep on the test slice (results/t1/)"
	@echo "make t2        T2 drift detection: drift run + clean run (results/T2_drift_detection/)"
	@echo "make t3        T3 drift run with timed switch to flatten-denoise (results/T3_respond_drift/)"

.PHONY: m3 t1 t2 t3

m3: t1 t2 t3 b2

t1:
	$(RUN) python3 analysis/t1_drift_sweep.py --slice test
	$(RUN) sh -c "python3 analysis/t1_report_text.py > results/t1/t1_report_text.txt"

t2:
	bash scripts/T2/drift_detection.sh
	sleep 180
	bash scripts/T2/clean_run.sh

t3:
	bash scripts/T3/prepare_switch.sh
	bash scripts/T3/respond_drift.sh timed

b2:
	$(RUN) python3 scripts/B2/confidence_drift.py