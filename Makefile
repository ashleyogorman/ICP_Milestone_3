CONTAINER ?= icp
RUN = docker exec -w /icp-milestone-3 -e PYTHONPATH=. $(CONTAINER)

help:
	@echo "make m3        regenerates everything from T1-T3"

m3:
	$(RUN) python3 
