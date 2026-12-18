class Is:


    def __init__(self, variable: str, label: str):
        self.variable, self.label = variable, label

    def degree(self, degrees) -> float:
        return degrees[self.variable][self.label]

    def references(self):
        return [(self.variable, self.label)]

    def __str__(self):
        return f"{self.variable} is {self.label}"


class Not:
    def __init__(self, term):
        self.term = term

    def degree(self, degrees) -> float:
        return 1.0 - self.term.degree(degrees)

    def references(self):
        return self.term.references()

    def __str__(self):
        return f"NOT ({self.term})"


class And:
    def __init__(self, *terms):
        self.terms = terms

    def degree(self, degrees) -> float:
        return min(t.degree(degrees) for t in self.terms)

    def references(self):
        return [r for t in self.terms for r in t.references()]

    def __str__(self):
        return "(" + " AND ".join(str(t) for t in self.terms) + ")"


class Or:
    def __init__(self, *terms):
        self.terms = terms

    def degree(self, degrees) -> float:
        return max(t.degree(degrees) for t in self.terms)

    def references(self):
        return [r for t in self.terms for r in t.references()]

    def __str__(self):
        return "(" + " OR ".join(str(t) for t in self.terms) + ")"


class Rule:

    def __init__(self, antecedent, output_label: str):
        self.antecedent = antecedent
        self.output_label = output_label

    def strength(self, degrees) -> float:
        return self.antecedent.degree(degrees)

    def __str__(self):
        return f"IF {self.antecedent} THEN output is {self.output_label}"
