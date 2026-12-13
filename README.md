# ML Computation CLI

A terminal-based Python toolkit for automating numerical calculations and introductory machine learning workflows. It combines 15 menu operations, reusable computation modules, matrix input caching and transparent intermediate results in one offline interface.

This focuses on a standalone CLI, numerical validation, maintainability, documentation and reproducible testing. See [development notes and attribution](docs/development.md).

## Interactive CLI Menu

<img width="543" height="395" alt="image" src="https://github.com/user-attachments/assets/a6a794ec-caa2-4a8d-b509-2cde038bc821" />

The toolkit provides 15 interactive numerical computing and machine learning operations.

## Linear Regression Demonstration

The following example demonstrates fitting a linear
regression model to a synthetic dataset, calculating
model weights, generating a prediction for an unseen
input, and evaluating prediction error.

<img width="622" height="881" alt="image" src="https://github.com/user-attachments/assets/569e3d61-5c5e-4692-bedb-500b081b8ab8" />

## Features

| Menu | Operation |
| --- | --- |
| 1 | Matrix inspection: shape, rank, determinant and applicable inverses |
| 2–3 | Solve linear systems `Xw = y` and `wX = y`, including least-squares solutions |
| 4–5 | Linear and polynomial regression |
| 6–7 | Ridge and ridge-polynomial regression (primal/dual/automatic form) |
| 8–9 | One-hot linear and polynomial least-squares classification |
| 10 | Pearson correlation and column statistics |
| 11 | Inspect cached input and result |
| 12 | Symbolic gradient descent with iteration history |
| 13 | Classification tree impurity: Gini, entropy and misclassification |
| 14 | Single-feature regression tree MSE and best binary split |
| 15 | K-means clustering with user-specified initial centroids |

## Quick start

Python 3.11 or newer is recommended. From the repository directory:

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

If you already have the dependencies installed, `python main.py` also works. Internet access is needed for installation, not for ordinary CLI use.

### Example: linear regression

Select option `4`, then enter the following values at the prompts:

```text
X:       0;1;2;3
Y:       1;3;5;7
Add bias/offset term: y
X_test:  4
Y_test:  [leave blank]
```

The model fits `y = 1 + 2x`, reports a near-zero training MSE and predicts `9` for the new input. For a reproducible automated demo, run `python -m examples.demo` with the environment's Python interpreter.

### Input conventions

- Enter one line per matrix: `1 2; 3 4` or `[[1,2],[3,4]]`. Semicolons separate rows. `1;2;3` is a column of three observations.
- Rows generally represent observations; columns represent features or targets.
- Use `-` to reuse the latest numeric input and `_` to reuse the latest cached result. Caches are in memory and reset on exit. Classification labels are not stored as numeric cached inputs; some operations only print results.
- Press Enter to accept a default or skip an optional field. Choose `0` to exit.
- For one-hot classification, supply labels (`low;low;high`) or a numeric target matrix. Predictions are class scores, not probabilities.
- Gradient descent accepts arithmetic, `^`/`**`, and common functions such as `sin`, `cos`, `exp`, `log` and `sqrt`. See the supported function list in `gradient_descent.py`.

See [examples](examples/README.md) for input sequences for every menu option.

## Repository layout

```text
main.py                          # interactive menu and input handling
common_utils.py                  # parsing, shared math and display
linear_regression.py             # ordinary least squares
polynomial_regression.py         # polynomial feature expansion
ridge_regression.py              # L2-regularised least squares
ridge_polynomial_regression.py   # polynomial ridge
one_hot_classification.py        # linear and polynomial classification
pearson_correlation.py           # statistics and pairwise correlations
gradient_descent.py              # symbolic differentiation and updates
decision_tree_utils.py           # impurity and regression splits
kmeans_utils.py                  # clustering and iteration history
tests/                           # numerical reference and CLI integration tests
examples/                        # synthetic examples and runnable demo
docs/                            # numerical conventions and development notes
.github/workflows/tests.yml       # continuous integration
```

## Testing

Run from the repository root, using the same Python interpreter as for installation:

```bash
python -m unittest discover -s tests -v
python -m examples.demo
```

The test suite includes reference-value checks for linear algebra, rank-deficient systems, polynomial degrees 1–6, ridge regularisation, classification, correlation, gradient descent, tree splits and K-means. It also drives each of the 15 menu routes and the exit option with simulated inputs. The workflow runs these checks on pushes and pull requests on Linux and Windows with Python 3.11 and 3.13.

## Numerical conventions and limitations

Ordinary least squares uses a minimum-norm pseudoinverse; ridge uses linear solves and penalises **all** coefficients, including the intercept. Polynomial models include all cross-feature terms and a constant column. This is a numerical learning and experimentation tool, not a production ML framework or a general symbolic solver. Large polynomial expansions can be expensive; rank-deficient extrapolation and floating-point results require care. The tree utility evaluates only a single-feature, one-level split. Gradient descent is not guaranteed to converge, and K-means depends on initialization. Use moderate, trusted local inputs; expression restrictions are not a computational-resource sandbox.

See [numerical methods](docs/numerical_methods.md) for formulas and implementation choices.

## License and acknowledgements

Distributed under the MIT License. The upstream copyright notice (2026 hykzr) is preserved in [LICENSE](LICENSE). NumPy, scikit-learn and SymPy are external dependencies with their own licenses. No dependency binaries are bundled.
