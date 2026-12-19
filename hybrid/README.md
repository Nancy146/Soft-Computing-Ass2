# hybrid/ : the neuro-fuzzy part, built with scikit-fuzzy

## What it does
A sequential pipeline, **NN -> fuzzy** (Part 2 of the assignment, "Neuro-Fuzzy, Sequential"). The assignment allows any
library for the fuzzy part, so the fuzzy logic uses **scikit-fuzzy** (installed with `pip install -r requirements.txt`). The neural network
itself is the team's own from-scratch code (no library).

```
30 raw features --scaler--> neural network --> malignancy score (0..1) --+
mean concave points, worst concave points, worst perimeter (raw) --------+--> fuzzy rules --> risk (0..100) --> benign / malignant
```

## Files
| File | What it holds |
|---|---|
| `wdbc_fuzzy.py` | The fuzzy system (class `WdbcFuzzy`): variables, fuzzy sets, the 9 rules, `predict` (risk) and `explain` |
| `hybrid_model.py` | `HybridModel`: raw rows in, risk / decision / explanation out (scaler -> NN -> fuzzy) |

## What the library does, and where it is used (same steps as Lab 4 / Lecture 11)
| Step | In the code |
|---|---|
| Membership functions | `fuzz.trimf` (triangle, 3 points) and `fuzz.trapmf` (trapezoid, 4 points; a repeated corner makes a shoulder) |
| Variables | `ctrl.Antecedent` (inputs) and `ctrl.Consequent` (output) with a `universe` (the range, as many points) |
| Fuzzification | done by the library when a rule is evaluated (the degree of each set at the crisp value) |
| Rules | `ctrl.Rule(a & b, c)`: `&` = AND (min), `|` = OR (max), `~` = NOT (1 - x) |
| Clipping + aggregation | `ctrl.ControlSystem`: each output set is cut at its rule strength, all are combined with max |
| Defuzzification | `defuzzify_method="centroid"` (centre of gravity of the aggregated shape) |

## Design decisions
- **Integration:** sequential NN -> fuzzy. The rules combine the NN score with the three features that best separate the
  classes (mean concave points, worst concave points, worst perimeter).
- **Fuzzy library:** the fuzzy part uses scikit-fuzzy. The library has no weighted-average defuzzification (it offers
  centroid, bisector, and mean / smallest / largest of maximum), so the output uses the **centroid**. Before the switch,
  a manual implementation with the same design agreed with the library to within 0.006 (on the 0-100 scale) on 404 test
  inputs, with no decision differences.

## Default settings
These settings can be changed, but any change must be chosen on validation data, never by looking at test results:
- feature sets: low = up to the benign median, high = from the malignant median, medium = the overlap (built from training data only);
- NN-score sets: low (0, 0, 0.25, 0.5), medium (0.25, 0.5, 0.75), high (0.5, 0.75, 1, 1);
- risk sets: five triangles on 0..100 (very low ... very high), spaced 25 apart;
- the 9 rules (3 from the NN score alone so there is never "no answer", 6 refinements using the features);
- "malignant" means risk >= 50; the NN-vs-features conflict rule gives a medium risk (`conflict_output="medium"`).

## How to run
```
pip install -r requirements.txt
python -m pytest                      # all tests (team's + fuzzy)
python -m experiments.hybrid_wdbc     # baseline vs hybrid on the 5 splits, writes results/hybrid_results.json
```
```python
hybrid = HybridModel.build(net, scaler, x_train, y_train, feature_names)   # net/scaler: trained Part 1 objects
hybrid.predict(x_raw)        # (n, 1) labels      hybrid.risk(x_raw)   # risk per patient
hybrid.explain(x_raw[0])     # NN score, fuzzy degrees, fired rules, risk, decision
```

## Result (5 random 80/20 splits, same data and network as the baseline)
Accuracy 97.37% +- 1.84 for both; malignant recall 94.91% +- 4.25 for both; the hybrid changed 0 decisions.
Most of the network's missed cancers look "medium" on the three features (only 2 of the 11 look benign on all three),
and none looks high on all three, so the disagreement rules, which need all three features to be high, do not fire. The hybrid keeps the baseline's accuracy and adds an interpretable risk level with an explanation.

## Limits
- no accuracy gain over the plain NN on this dataset with these three features;
- the fuzzy sets and rules are hand-designed, not learned;
- the fuzzy part is rebuilt from the training data (no save/load for it; the NN and scaler already have save/load).
