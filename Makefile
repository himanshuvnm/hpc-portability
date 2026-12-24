.PHONY: test smoke
test:
	python -m unittest discover -s tests -v
smoke:
	hpc-inspect
	hpc-device --device cpu
	hpc-preflight --device cpu
	hpc-scaling benchmarks/strong.csv --mode strong
	hpc-scaling benchmarks/weak.csv --mode weak
