#!/usr/bin/env bash
# Build paper/main.pdf and run the submission checks.
#
#   ./build.sh          build only (pdflatex + bibtex + pdflatex x2)
#   ./build.sh --check  build, then verify layout, page budget and formalities
#
# Requires pdflatex and bibtex on PATH (TinyTeX works: export PATH=~/.TinyTeX/bin/*:$PATH).
set -euo pipefail
cd "$(dirname "$0")"

TEX="${TEX:-pdflatex}"
BIBTEX="${BIBTEX:-bibtex}"

rm -f main.aux main.bbl main.blg main.out

# build.log always holds the *final* pass, so that the checks see the settled
# state (earlier passes legitimately report undefined citations).
"$TEX" -interaction=nonstopmode -halt-on-error main.tex > pass1.log 2>&1 || { tail -40 pass1.log; exit 1; }
"$BIBTEX" main > bib.log 2>&1 || { tail -40 bib.log; exit 1; }
"$TEX" -interaction=nonstopmode -halt-on-error main.tex > pass2.log 2>&1 || { tail -40 pass2.log; exit 1; }
"$TEX" -interaction=nonstopmode -halt-on-error main.tex > build.log 2>&1 || { tail -40 build.log; exit 1; }

echo "built $(pwd)/main.pdf"
grep -E "^(Overfull|Underfull|LaTeX Warning: (Citation|Reference))" build.log | sort | uniq -c | sed 's/^/  /' || true

if [[ "${1:-}" == "--check" ]]; then
  echo
  python3 ../tools/check_paper.py main.pdf --log build.log
fi
