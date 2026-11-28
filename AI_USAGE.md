# AI Tool Usage Disclosure

I used an AI coding assistant (Claude) as a pair-programming tool throughout this
submission, to inspect the data and to draft code, tests, and documentation. The
design decisions were mine, and I reviewed, tested, and verified everything it
produced before keeping it.

Verification was by measurement rather than trust: I scored each change with the
provided evaluator, selected the readmission model by 5-fold cross-validation on
the 120 training notes rather than the small 30-case public split, and added unit
tests for the behaviour I relied on. I caught and corrected cases where an initial
attempt was wrong (for example a name regex that spanned a line break, and an
over-strong claim about a worst-site score). A fuller account of the workflow will
accompany the final submission.
