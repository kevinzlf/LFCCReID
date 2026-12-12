PAPER := paper

.PHONY: paper test clean sync

paper:
	cd $(PAPER) && latexmk -pdf -interaction=nonstopmode main.tex

paper-oneshot:
	cd $(PAPER) && pdflatex -interaction=nonstopmode main.tex && \
	  bibtex main && pdflatex -interaction=nonstopmode main.tex && \
	  pdflatex -interaction=nonstopmode main.tex

test:
	python3 tests/test_core.py

clean:
	cd $(PAPER) && latexmk -c && rm -f main.bbl main.blg
