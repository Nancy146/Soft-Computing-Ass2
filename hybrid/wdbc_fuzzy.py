import warnings

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

warnings.filterwarnings("ignore", category=DeprecationWarning, module="skfuzzy")

FEATURES = {"mc": "mean concave points", "wc": "worst concave points", "wp": "worst perimeter"}

NN_SETS = {"low": (0, 0, 0.25, 0.5), "medium": (0.25, 0.5, 0.75), "high": (0.5, 0.75, 1, 1)}
RISK_SETS = {"very low": (0, 0, 25), "low": (0, 25, 50), "medium": (25, 50, 75),
             "high": (50, 75, 100), "very high": (75, 100, 100)}


def add_sets(variable, sets):
    for label, points in sets.items():
        shape = fuzz.trimf if len(points) == 3 else fuzz.trapmf
        variable[label] = shape(variable.universe, list(points))


def feature_sets(benign_values, malignant_values, hi):

    a = float(np.median(benign_values))
    c = float(np.median(malignant_values))
    mid = (a + c) / 2
    return {"low": (0, 0, a, mid), "medium": (a, mid, c), "high": (mid, c, hi, hi)}


class WdbcFuzzy:

    def __init__(self, x_train, y_train, feature_names, conflict_output="medium"):
        self.inputs = {"nn": ctrl.Antecedent(np.linspace(0, 1, 1001), "nn")}
        add_sets(self.inputs["nn"], NN_SETS)
        for short, column in FEATURES.items():
            values = x_train[:, feature_names.index(column)]
            hi = float(values.max()) * 2
            variable = ctrl.Antecedent(np.linspace(0, hi, 2001), short)
            add_sets(variable, feature_sets(values[y_train[:, 0] == 0], values[y_train[:, 0] == 1], hi))
            self.inputs[short] = variable
        self.risk = ctrl.Consequent(np.linspace(0, 100, 1001), "risk", defuzzify_method="centroid")
        add_sets(self.risk, RISK_SETS)

        self.rule_texts, self.rules, self.rule_outputs = self._build_rules(conflict_output)
        self.simulation = ctrl.ControlSystemSimulation(ctrl.ControlSystem(self.rules))

    def _build_rules(self, conflict_output):

        nn, mc, wc, wp = (self.inputs[k] for k in ("nn", "mc", "wc", "wp"))
        risk = self.risk
        high_ev = wc["high"] | wp["high"] | mc["high"]          # any feature looks malignant
        strong_ev = wc["high"] & wp["high"] & mc["high"]        # all three look malignant
        low_ev = wc["low"] & wp["low"] & mc["low"]              # all three look benign
        table = [
            ("IF nn is low THEN risk is low", nn["low"], "low"),
            ("IF nn is medium THEN risk is medium", nn["medium"], "medium"),
            ("IF nn is high THEN risk is high", nn["high"], "high"),
            ("IF nn is low AND all three features are low THEN risk is very low", nn["low"] & low_ev, "very low"),
            ("IF nn is high AND all three features are high THEN risk is very high", nn["high"] & strong_ev, "very high"),
            ("IF nn is medium AND all three features are high THEN risk is high", nn["medium"] & strong_ev, "high"),
            ("IF nn is medium AND all three features are low THEN risk is low", nn["medium"] & low_ev, "low"),
            (f"IF nn is low AND all three features are high THEN risk is {conflict_output}", nn["low"] & strong_ev, conflict_output),
            ("IF nn is high AND NOT any feature is high THEN risk is medium", nn["high"] & ~high_ev, "medium"),
        ]
        return [t[0] for t in table], [ctrl.Rule(t[1], risk[t[2]]) for t in table], [t[2] for t in table]

    def _set_inputs(self, values):
        self.last_inputs = {}
        for name, variable in self.inputs.items():
            lo, hi = variable.universe[0], variable.universe[-1]
            self.last_inputs[name] = float(min(max(values[name], lo), hi))
            self.simulation.input[name] = self.last_inputs[name]

    def predict(self, values: dict) -> float:
        self._set_inputs(values)
        self.simulation.compute()
        return float(self.simulation.output["risk"])

    def explain(self, values: dict) -> dict:
        risk = self.predict(values)
        fuzzified = {name: {label: float(fuzz.interp_membership(v.universe, v[label].mf,
                                                                 self.last_inputs[name]))
                            for label in v.terms}
                     for name, v in self.inputs.items()}
        strengths = [float(rule.aggregate_firing[self.simulation]) for rule in self.rules]
        fired = [(text, strength) for text, strength in zip(self.rule_texts, strengths) if strength > 0]
        output_strengths = {label: 0.0 for label in self.risk.terms}
        for label, strength in zip(self.rule_outputs, strengths):
            output_strengths[label] = max(output_strengths[label], strength)
        return {"fuzzified": fuzzified, "fired_rules": fired, "output_strengths": output_strengths, "risk": risk}


def build_fuzzy_system(x_train, y_train, feature_names, conflict_output="medium"):
    return WdbcFuzzy(x_train, y_train, feature_names, conflict_output)
