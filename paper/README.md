# Ad Hoc Networks manuscript

This directory contains the Elsevier CAS double-column manuscript source.

## Build

Run from this directory with a TeX distribution that provides `pdflatex` and `bibtex`:

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

All experiment figures included by `main.tex` are PDF vector files copied from
`results/paper_figures`. Do not replace them with the PNG previews.

The current draft has also been compiled successfully with Tectonic 0.16.9;
`main.pdf` is the generated nine-page preview.

## Before submission

- Replace author, affiliation, email, ORCID, and CRediT placeholders.
- Confirm the repository/data-availability wording.
- Rebuild all figures from the final CSV tables if results change.
- Re-run BibTeX and inspect every DOI and capitalization-sensitive acronym.
- Add any required funding statement, acknowledgments, and AI-use declaration.
