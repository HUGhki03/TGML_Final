export PATH := /Library/TeX/texbin:$(PATH)
# The project folder syncs to iCloud, which can mark the editable-install .pth
# file hidden; Python 3.12 then skips it. Put src/ on the path explicitly.
export PYTHONPATH := $(abspath ..)/src
export MPLCONFIGDIR := $(abspath ..)/.cache/matplotlib
SCHEMATIC := ../figures/fig1_schematic
TEXFLAGS := -interaction=nonstopmode -halt-on-error -file-line-error

RUN := $(or $(shell sed -n 's/^\\newcommand{\\run}{\([^}]*\)}.*/\1/p' main.tex),smoke)
NUMBERS := ../results/$(RUN)/numbers.tex
TABLE_NAMES := table1 table2 contrasts appendix_coverage appendix_budget \
               appendix_titration appendix_sensitivity appendix_binwidth appendix_curvature
TABLES := $(addprefix ../results/$(RUN)/report_,$(addsuffix .tex,$(TABLE_NAMES)))

REPORT_FIGURES := $(foreach name,report_fig2_codes report_fig3_budget_titration,$(addprefix ../figures/$(RUN)/$(name).,pdf png))

.PHONY: all clean FORCE report-tables report-figures
all: main.pdf

# Optional files can arrive or disappear between builds. Re-evaluate
# IfFileExists even when the LaTeX sources themselves have not changed.
main.pdf: FORCE $(NUMBERS) $(TABLES) $(REPORT_FIGURES) main.tex references.bib neurips_2026.sty $(SCHEMATIC).pdf $(SCHEMATIC).png
	if command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -g $(TEXFLAGS) main.tex; \
	else \
		pdflatex $(TEXFLAGS) main.tex && bibtex main && \
		pdflatex $(TEXFLAGS) main.tex && pdflatex $(TEXFLAGS) main.tex; \
	fi

$(NUMBERS): FORCE make_numbers.py ../configs/frozen.yaml
	cd .. && .venv/bin/python report/make_numbers.py --run $(RUN)

# One invocation generates the full set, including under parallel make.
$(TABLES): report-tables
	@test -f $@

report-tables: make_tables.py make_numbers.py ../configs/frozen.yaml
	cd .. && .venv/bin/python report/make_tables.py --run $(RUN)

$(REPORT_FIGURES): report-figures
	@test -f $@

report-figures: make_figures.py
	if test -f ../results/$(RUN)/h2_predictions.npz; then \
		cd .. && .venv/bin/python report/make_figures.py --run $(RUN); \
	else \
		echo "h2_predictions.npz absent: keeping the tracked report figures"; \
	fi

$(SCHEMATIC).pdf: make_schematic.py ../configs/frozen.yaml
	cd .. && .venv/bin/python report/make_schematic.py

$(SCHEMATIC).png: $(SCHEMATIC).pdf
	@test -f $@ || (cd .. && .venv/bin/python report/make_schematic.py)

clean:
	$(RM) main.pdf main.aux main.bbl main.blg main.fdb_latexmk main.fls \
		main.log main.out main.synctex.gz
