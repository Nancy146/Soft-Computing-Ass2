from dataclasses import dataclass

from hybrid import defuzzify


class FuzzyVariable:

    def __init__(self, name: str, sets):
        self.name = name
        self.sets = {s.name: s for s in sets}

    def fuzzify(self, x: float):
        return {label: s.membership(x) for label, s in self.sets.items()}

    def universe(self):
        points = [p for s in self.sets.values() for p in s.points]
        return min(points), max(points)


@dataclass
class Inference:
    fuzzified: dict          
    rule_strengths: list     
    output_strengths: dict   


class FuzzySystem:
    def __init__(self, inputs, output: FuzzyVariable, rules):
        self.inputs = {v.name: v for v in inputs}
        self.output = output
        self.rules = list(rules)
        self._check_rules()

    def _check_rules(self):

        for rule in self.rules:
            for variable, label in rule.antecedent.references():
                if variable not in self.inputs or label not in self.inputs[variable].sets:
                    raise ValueError(f"unknown '{variable} is {label}' in rule: {rule}")
            if rule.output_label not in self.output.sets:
                raise ValueError(f"unknown output label '{rule.output_label}' in rule: {rule}")

    def infer(self, crisp_inputs: dict) -> Inference:
        fuzzified = {name: var.fuzzify(crisp_inputs[name]) for name, var in self.inputs.items()}
        strengths = [rule.strength(fuzzified) for rule in self.rules]

        output_strengths = {label: 0.0 for label in self.output.sets}
        for rule, s in zip(self.rules, strengths):
            output_strengths[rule.output_label] = max(output_strengths[rule.output_label], s)
        return Inference(fuzzified, strengths, output_strengths)

    def predict(self, crisp_inputs: dict, method: str = "weighted_average"):

        out = self.infer(crisp_inputs).output_strengths
        sets = self.output.sets
        if method == "weighted_average":
            return defuzzify.weighted_average(sets, out)
        lo, hi = self.output.universe()
        if method == "centroid":
            return defuzzify.centroid(sets, out, lo, hi)
        if method == "mean_of_max":
            return defuzzify.mean_of_max(sets, out, lo, hi)
        raise ValueError(f"unknown defuzzification method: {method}")
