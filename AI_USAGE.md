# AI Tool Usage Disclosure

I, Muhammad Ahmad, used an AI coding assistant (Claude, from Anthropic, through
the Claude Code command-line tool) as an active pair-programmer throughout this
challenge. This note records honestly what the tool did, what I did, and how I
checked its output, because the brief asks for transparent and critical use
rather than undisclosed use.

## How I worked with it

I treated the assistant as a fast but fallible collaborator. I set the direction
and the design, asked it to inspect the data and draft implementations, and then
kept its output only after I had read it and confirmed it by measurement. In
practice it produced initial drafts of code, tests, and documentation, which I
then reviewed, revised, and verified. Nothing went in because the tool suggested
it; it went in because I checked it, measured it, and understood it.

## Where it was used, and what I verified

- **Data inspection.** I used it to read and summarise the synthetic notes and
  the data dictionary, so I could see the per-site formats and the label balance
  before writing any rules.

- **De-identification and extraction (`src/baseline.py`).** It helped draft
  the regular expressions and the synonym and abbreviation maps. I verified every
  change by running the provided evaluator and reading the failing cases, and I
  found and fixed real mistakes this way. Two examples: a name pattern that
  crossed a line break and swallowed the next word, and an LVEF pattern that read
  "100%" as 10 because it only accepted two digits.

- **Readmission model and federated learning (`src/model.py`).** It helped draft
  the numpy logistic regression, the FedAvg aggregation, and the
  differential-privacy variant. I checked the mathematics myself. I caught a privacy bug where the
  aggregate noise was divided by the total number of patients instead of the
  number of hospital nodes, which made the added noise far too small, and I
  corrected it to a proper client-level mechanism. I recomputed the Renyi-DP
  epsilon by hand to confirm the accountant, and I selected the model by 5-fold
  cross-validation rather than the 30-case public split after seeing how noisy
  that small split was.

- **Report and tests (`REPORT.md`, `tests/`).** It helped draft both. I checked that
  every number in the report recomputes from the code, kept each claim matched to
  what the implementation actually does, and corrected places where an early
  draft overstated a result. For example, I reframed "federated equals
  centralized" as a correctness check expected for this convex objective rather
  than a finding, and I corrected a claim that only weights are exchanged, since
  the feature standardizer is fit on pooled statistics.

## What is my own

The approach, the design decisions, the reading of the results, and the honesty
of the reporting are mine. I can explain and defend every component: why the
federated and centralized models coincide here, why the small-split score is
noisy and the cross-validated estimate is the one to trust, and what the privacy
mechanism does and does not protect. The assistant made me faster; it did not
make the decisions.

No AI tool was used on real patient data. All data in this challenge is the
synthetic data provided with it.
