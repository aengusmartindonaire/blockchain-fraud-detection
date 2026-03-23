.PHONY: install test lint train evaluate visualize all clean

install:
	pip install -r requirements.txt
	pip install -e ".[dev]"

test:
	pytest tests/ -v

train:
	python cli.py train --model all

evaluate:
	python cli.py evaluate --model all

visualize:
	python cli.py visualize --type all

all: train evaluate visualize

clean:
	rm -rf outputs/models/* outputs/figures/* outputs/reports/*
	rm -rf data/processed/*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
