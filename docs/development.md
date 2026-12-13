# Development notes and attribution

## Source and scope

The implementation derives from [hykzr/ee2211-solver](https://github.com/hykzr/ee2211-solver). The archived upstream repository identifies revision `be93c637ce6b42a39e57c1cdf13611aef71e4d5b` and includes an MIT license, copyright (c) 2026 hykzr. The archived intermediate CLI and audited CLI carried the same license. That notice is retained verbatim in this distribution. The upstream CLI and computation modules form the basis of the current code; the upstream web application, artwork and course materials are not included.

The MIT grant in the archive allows modification and redistribution subject to preserving the notice and license. This assessment is based on the archived files, not a live verification of the upstream repository or a legal opinion. Do not represent the upstream implementation as original work. Check that you have permission to publish any future additions and do not add restricted coursework or third-party datasets.

## AI-assisted development

The CLI was adapted and iterated with AI assistance, including an audit of numerical edge cases, source organisation, comments, documentation, testing and this portfolio refactor. The original 15 menu operations and broad module layout were intentionally preserved. This is a derivative software project; the AI-generated changes and tests should be reviewed and understood by the repository maintainer before claiming proficiency or independent authorship.

## Changes inherited from the numerical audit

- Correct ridge solutions for square as well as rectangular matrices; zero regularisation uses the minimum-norm pseudoinverse.
- Avoid explicit matrix inversion for ridge normal equations and use SVD-based pseudoinverses for valid left/right inverses.
- Correct misleading relative-tolerance rounding in numerical output.
- Distinguish singular square matrices from full-rank square matrices.
- Provide intercept controls for linear and ridge models and one-hot linear classification.
- Improve validation of class counts, labels, gradient parameters and single-feature tree data.
- Preserve small but nonzero variation when calculating Pearson correlation.

## Portfolio refactor

- Keep the original flat module layout and menu order; standardise file names to snake_case and update imports and tests. Standardise one-hot function names and the `ridge_lambda` argument; old Python import names are not retained.
- Add module/function docstrings, targeted comments, a technical reference, synthetic examples and a CI workflow.
- Show array input help, retry invalid input iteratively, handle end-of-input gracefully, and avoid terminal clearing when output is redirected.
- Label residual root mean squared error accurately rather than as a statistical standard error; validate matching target and prediction shapes to avoid accidental broadcasting.
- Construct gradient cost expressions from a restricted AST instead of evaluating arbitrary text as SymPy syntax. The supported mathematical functions are explicitly listed; advanced SymPy syntax outside that list is no longer accepted. This reduces code execution exposure, but is not a general-purpose security sandbox or denial-of-service protection.

## Dependencies

| Dependency | Purpose | Upstream license |
| --- | --- | --- |
| NumPy | Matrix operations, linear solves and numerical arrays | BSD-3-Clause |
| scikit-learn | Polynomial feature expansion | BSD-3-Clause |
| SymPy | Symbolic differentiation and matrix display | BSD-3-Clause |

Dependencies are installed separately via pip, not redistributed. Transitive packages have their own licenses. Refer to their distributions for complete notices.

## Local verification

The adapted version was tested on Linux with Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0 and SymPy 1.14.0: 51 unittest cases passed, including the simulated 15-menu integration check, and the synthetic demo completed successfully. The GitHub Actions workflow is included but has not yet been executed on GitHub; Windows and Python 3.11 coverage is configured, not independently verified here.
