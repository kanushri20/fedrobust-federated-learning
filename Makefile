.PHONY: install test app demo docs clean
install: ; pip install -r requirements.txt
test: ; python -m pytest -q
app: ; streamlit run app.py
demo: ; python run_experiment.py --algos fedavg fedprox fedhaa --seeds 3 --set train.rounds=25 data.alpha=0.1
docs: ; cd docs && latexmk -pdf -interaction=nonstopmode FedRobust_Technical.tex FedRobust_Teaching_Guide.tex
clean: ; rm -rf results/*.json results/*.csv .pytest_cache; find . -name __pycache__ -exec rm -rf {} +
