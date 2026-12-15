CONTAINER ?= icp
RUN = docker exec -w /icp-milestone-3 -e PYTHONPATH=. $(CONTAINER)

help:
	@echo "make m3        regenerates everything from T1-T3"
	@echo "make t1        T1 drift sweep on the test slice (results/t1/)"

.PHONY: m3 t1 t2 t3

t2:
	bash scripts/T2/drift_detection.sh
	sleep 180
	bash scripts/T2/clean_run.sh

m3: t1 t2 t3

# Alex
t1:
	$(RUN) python3 analysis/t1_drift_sweep.py --slice test
