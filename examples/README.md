# Interactive examples

Start the app with `python main.py`. Each row below is a fresh example; enter the option number first, then the successive inputs. Press Enter at `[blank]`; press Enter again after a result to return to the menu. All data are small synthetic examples. For an automated example script, run `python -m examples.demo` from the root.

| Option | Inputs in prompt order | Expected key result |
| --- | --- | --- |
| 1 | `1 2;3 4` | Rank 2; determinant -2 |
| 2 | `1 0;0 1` → `5;7` | Column solution [5, 7] |
| 3 | `1 0;0 1` → `5 7` | Row solution [5, 7] |
| 4 | `0;1;2;3` → `1;3;5;7` → `y` → `4` → [blank] | Prediction 9 |
| 5 | `0;1;2;3` → `1;4;9;16` → `2` → `4` → [blank] | Prediction 25 |
| 6 | `1 0;0 1` → `2;4` → `1` → `auto` → `n` → [blank] | Ridge weights [1, 2] |
| 7 | `0;1` → `0;0` → `1` → `2` → `auto` → [blank] | Zero weights |
| 8 | `0;1;2;3` → `low;low;high;high` → `y` → `0;3` | Labels low, high |
| 9 | `0;1;2;3` → `low;low;high;high` → `2` → `0;3` | Labels low, high |
| 10 | `1;2;3` → `2;4;6` | Correlation +1 |
| 11 | Run option 2 first; then choose 11 | Displays cached input and solution |
| 12 | `x^2+y^2` → `1,2` → `0.25` → `2` → [blank] | Final parameters [0.25, 0.5] |
| 13 | `3 1;1 3` → `all` | Weighted Gini 0.375 |
| 14 | `1;2;3;4` → `2;2;10;10` → [blank] → `y` | Best threshold 2.5; split MSE 0 |
| 15 | `0;1;10;11` → `0;10` → [blank] | Final centroids 0.5, 10.5; cost 1 |

For option 7, use `0;1`, `0;0`, `1` (lambda), `2` (degree), `auto` (form), then `[blank]` to skip test samples. The ridge fit gives zero weights.
