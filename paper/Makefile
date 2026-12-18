# Build the EARS manuscript.
#   make            -> main.pdf (pdflatex + bibtex + pdflatex x2)
#   make check      -> overfull/undefined/layout audit of main.pdf
#   make figures    -> regenerate paper/figures from the archived artifacts
#   make clean      -> remove intermediate files

TEX      ?= pdflatex
BIBTEX   ?= bibtex
MAIN      = main

.PHONY: all clean check figures distclean

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex refs.bib ieeecolor.cls jsen.sty LOGO-jsen-web.eps LOGO-jsen-web-eps-converted-to.pdf figures/fig_loss.pdf figures/fig_confusion.pdf figures/fig_clip_accuracy.pdf figures/fig_ablation.pdf figures/graphical_abstract.png
	$(TEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex > pass1.log 2>&1 || (tail -40 pass1.log; exit 1)
	$(BIBTEX) $(MAIN) > bib.log 2>&1 || (tail -40 bib.log; exit 1)
	$(TEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex > pass2.log 2>&1 || (tail -40 pass2.log; exit 1)
	$(TEX) -interaction=nonstopmode -halt-on-error $(MAIN).tex > build.log 2>&1 || (tail -40 build.log; exit 1)
	@echo "built $(MAIN).pdf"

figures:
	python3 ../tools/make_paper_figures.py

check: $(MAIN).pdf
	python3 ../tools/check_paper.py $(MAIN).pdf --log build.log

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).fls $(MAIN).fdb_latexmk build.log bib.log pass1.log pass2.log

distclean: clean
	rm -f $(MAIN).pdf
