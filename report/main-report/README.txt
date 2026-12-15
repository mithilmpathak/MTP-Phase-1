MTP Phase 1 Report - LaTeX template
Department of Computer Science and Engineering, IIT Madras

HOW TO USE
1. Upload this zip to Overleaf (New Project > Upload Project), or unzip it locally.
2. In main.tex, fill in your title, name, roll number, guide and month.
3. Write the abstract in chapters/abstract.tex and your chapters in the chapters folder.
   To add or remove a chapter, edit the \input lines in main.tex.
4. Add references to references.bib (BibTeX). Cite with \citet{key} or \citep{key}.
5. Put figures in the figures folder.

COMPILING LOCALLY
   latexmk -pdf main.tex
or
   pdflatex main; bibtex main; pdflatex main; pdflatex main

FILES
   main.tex          your details and the list of chapters
   mtpreport.cls     page layout (no need to edit)
   chapters/         abstract and chapter files
   references.bib    BibTeX references
   logos/            CSE and IIT Madras logos
   figures/          your figures
