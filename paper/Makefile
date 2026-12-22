.PHONY: all tables figures pdf release-assets clean

PYTHON ?= $(shell if [ -x ../.venv/bin/python ]; then echo ../.venv/bin/python; else echo python3; fi)
LATEXMK ?= latexmk
TECTONIC ?= tectonic
VERSION ?= v0.1.0-dev
PRIMARY_CLOCK ?= 2200
SOURCE_DATE_EPOCH ?= $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
REPO_ROOT := $(abspath ..)
RELEASE_DIR := $(REPO_ROOT)/release

all: tables figures pdf

tables:
	$(PYTHON) ../scripts/populate_paper_metrics.py --primary-clock $(PRIMARY_CLOCK) --out-tex-dir tables

figures:
	$(PYTHON) ../scripts/plot_latest_results.py --primary-clock $(PRIMARY_CLOCK) --out-dir figures

pdf: tables figures main.tex references.bib
	@if command -v $(LATEXMK) >/dev/null 2>&1 && command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then \
		$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex; \
	elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex && \
		bibtex main && \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex && \
		pdflatex -interaction=nonstopmode -halt-on-error main.tex; \
	elif command -v $(TECTONIC) >/dev/null 2>&1 || [ -x $(TECTONIC) ]; then \
		$(TECTONIC) -X compile main.tex; \
	else \
		echo "Error: working latexmk/pdflatex+bibtex or tectonic required to compile main.tex." >&2; \
		exit 1; \
	fi

release-assets: tables figures main.tex references.bib
	@mkdir -p $(RELEASE_DIR)
	@printf '\\ifx\\pdfinfoomitdate\\undefined\\else\\pdfinfoomitdate=1\\pdfsuppressptexinfo=-1\\pdftrailerid{}\\fi\\input{main.tex}\n' > release_main.tex
	@if command -v $(LATEXMK) >/dev/null 2>&1 && command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then \
		SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) FORCE_SOURCE_DATE=1 \
		$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -jobname=isocast-$(VERSION) release_main.tex; \
	elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then \
		SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode -halt-on-error -jobname=isocast-$(VERSION) release_main.tex && \
		bibtex isocast-$(VERSION) && \
		SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode -halt-on-error -jobname=isocast-$(VERSION) release_main.tex && \
		SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode -halt-on-error -jobname=isocast-$(VERSION) release_main.tex; \
	elif command -v $(TECTONIC) >/dev/null 2>&1 || [ -x $(TECTONIC) ]; then \
		SOURCE_DATE_EPOCH=$(SOURCE_DATE_EPOCH) $(TECTONIC) -X compile release_main.tex && mv release_main.pdf isocast-$(VERSION).pdf; \
	else \
		echo "Error: working latexmk/pdflatex+bibtex or tectonic required to build release PDF." >&2; \
		exit 1; \
	fi
	@mv isocast-$(VERSION).pdf $(RELEASE_DIR)/isocast-$(VERSION).pdf
	@rm -f release_main.tex isocast-$(VERSION).aux isocast-$(VERSION).bbl isocast-$(VERSION).blg isocast-$(VERSION).log isocast-$(VERSION).out isocast-$(VERSION).toc isocast-$(VERSION).fls isocast-$(VERSION).fdb_latexmk
	@cd $(RELEASE_DIR) && sha256sum isocast-$(VERSION).pdf > SHA256SUMS.txt
	@echo "Built release assets in $(RELEASE_DIR):"
	@cat $(RELEASE_DIR)/SHA256SUMS.txt

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc main.fls main.fdb_latexmk \
	      release_main.* isocast-*.aux isocast-*.bbl isocast-*.blg isocast-*.log isocast-*.out isocast-*.toc isocast-*.fls isocast-*.fdb_latexmk
