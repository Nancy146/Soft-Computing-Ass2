import numpy as np

from hybrid.wdbc_fuzzy import FEATURES, build_fuzzy_system


class HybridModel:
    def __init__(self, net, scaler, fuzzy_system, feature_names, threshold: float = 50.0):
        self.net = net                      
        self.scaler = scaler                
        self.fuzzy = fuzzy_system           
        self.threshold = threshold          
        self.columns = {short: feature_names.index(column) for short, column in FEATURES.items()}

    @classmethod
    def build(cls, net, scaler, x_train, y_train, feature_names, conflict_output="medium", threshold=50.0):

        fuzzy = build_fuzzy_system(x_train, y_train, feature_names, conflict_output)
        return cls(net, scaler, fuzzy, feature_names, threshold)

    def nn_scores(self, x):

        return self.net.predict(self.scaler.transform(np.atleast_2d(x)))[:, 0]

    def _fuzzy_inputs(self, row, score):
        return {"nn": float(score), **{short: float(row[j]) for short, j in self.columns.items()}}

    def risk(self, x):

        x = np.atleast_2d(x)
        scores = self.nn_scores(x)
        return np.array([self.fuzzy.predict(self._fuzzy_inputs(row, s)) for row, s in zip(x, scores)])

    def predict(self, x):

        return (self.risk(x) >= self.threshold).astype(float).reshape(-1, 1)

    def explain(self, row):

        row = np.asarray(row, dtype=float)
        score = float(self.nn_scores(row)[0])
        inputs = self._fuzzy_inputs(row, score)
        inference = self.fuzzy.infer(inputs)
        risk = self.fuzzy.predict(inputs)
        fired = [(str(rule), strength) for rule, strength in zip(self.fuzzy.rules, inference.rule_strengths)
                 if strength > 0]
        return {"nn_score": score, "fuzzified": inference.fuzzified, "fired_rules": fired,
                "output_strengths": inference.output_strengths, "risk": risk,
                "decision": "malignant" if risk >= self.threshold else "benign"}
