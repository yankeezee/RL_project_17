# ViZDoom project report

Both layouts share the same English manuscript, results, figures, references and contributions.

## Course report

Use main.tex as the main document and choose XeLaTeX. This layout uses the standard article class, Latin Modern and A4 paper. Run twice for references.

    xelatex main.tex
    xelatex main.tex

## Conference paper

Select conference.tex as the main document and pdfLaTeX as compiler. The IEEEtran conference class is supplied by TeX Live and MiKTeX. The main text uses two columns. The supplementary tables and plots are set in one column for readability.

    pdflatex conference.tex
    pdflatex conference.tex

## Figure 1

Both layouts include overview.pdf. The four panels are drawn in TikZ from a single source, overview.tex. To change the schematic, example masks, masses or probability comparison, edit that file and rebuild it at the project root before compiling the report.

    pdflatex overview.tex

The 32-step masks each have eight missing observations. The first 11 L4 observations define 10 nonterminal transitions. The example uses illustrative priority masses. The plotted probabilities are worked examples, separate from the empirical estimates in the results section.

## Figures 2 through 9

The included vector PDFs are ready to use. To change the graphs, run the following command at the project root with Python 3, Matplotlib, NumPy and pandas.

    python plots.py

The script reads nine CSV files from plot-data/ and renders the figures in two layouts. It uses Times New Roman when installed, with fallbacks to Nimbus Roman, Liberation Serif or DejaVu Serif. Both papers use the wide figures in the appendix. Recompile the paper after rebuilding the graphs.

## Editing

Upload the ZIP directly as a project or extract it locally. Compile from the directory containing both root files. Neither BibTeX nor Python is required.

- manuscript.tex contains the abstract and all numbered sections through the conclusion.
- appendix.tex contains supporting evidence, reproducibility details and the contributions at the end.
- references.tex contains the bibliography. settings.tex defines shared commands.
- figures/ contains wide vector plots. compact/ contains plots arranged for the IEEE column width. tables/ contains the data rows used by both versions.
- The two arguments of wideeq select the standard and column-width versions of longer equations. The two arguments of iflayout select material for the course and IEEE layouts, respectively.

The [replication guide](../study/) covers the run logs, evaluation traces and analysis scripts. The runtime table uses [wallclock.csv](../results/final/report/wallclock.csv) and [sample_efficiency.csv](../results/final/report/sample_efficiency.csv).
