.PHONY: all figures pdf clean

all: figures pdf

figures:
	/usr/bin/python3 scripts/generate_canonical_figures.py

pdf:
	latexmk -pdf -interaction=nonstopmode main.tex

clean:
	latexmk -C main.tex
