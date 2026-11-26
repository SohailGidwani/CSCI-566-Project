# Poster overview assets

Sized for the single-page overview, separate from the full-screen gallery in `../figures/`. Rebuild with
`python3 -m scripts.poster_assets`; verify with `python3 -m scripts.poster_assets --check`. Zero model executions.

**Placement.** Insert each PDF (or SVG) at 100% on a 16 x 10 inch canvas (PowerPoint) or a 1152 x 720 pt slide
(Keynote). Do not shrink them: the chart's smallest text is 20 pt and the diagrams' is 18 pt in canvas points. On the
14-inch MacBook Pro the canvas displays about 11.9 inches wide, so 20 canvas pt appear as roughly 15 pt.

## overview_graph_result (9.4 x 4.3 in)
Run 037 data, identical source pointers to gallery Figure 01, without its built-in title and footnote. The poster text
must carry: run 037, one seed, cap 8, train n=1,200 and ID validation n=400 at depths 1-4, supplied endpoint binding,
selected (step 250) versus final (step 2,000) roles, and the failed full-depth input audit. Bar labels are rounded to
whole percentages; exact values are in `evidence.csv`. Dotted lines: constant-class baseline chosen from training labels.

## operator_example (5.5 x 4.2 in)
Hand-specified schematic, not a generated puzzle or a measured result. Values come from the frozen v3 tables in
`src/data/operators.py` and match `report/illustrative_example.json`. The gold answer is the left fold (1·2)·4. S3 gives
3 under either grouping (associative); the Latin rule gives 4 versus 5. This shows non-associativity; it is not a loop
lower bound.

## model_sketch (8.0 x 2.6 in)
The structured model behind run 037 (and 033/034): 32 edge records plus one query record, with four supplied
endpoint-match flags per edge, one shared Transformer layer repeated with the encoded input re-injected and no
loop-index embedding, and a six-class readout from the query state. Learned stopping was never trained. The original
atomic 100-token model is drawn separately in `report/figures/architecture.svg`; do not mix the two.
