import numpy as np

from hybrid.fuzzy_system import FuzzySystem, FuzzyVariable
from hybrid.membership import FuzzySet
from hybrid.rules import And, Is, Not, Or, Rule


FEATURES = {"mc": "mean concave points", "wc": "worst concave points", "wp": "worst perimeter"}


def feature_variable(name, benign_values, malignant_values, hi):
   
    a = float(np.median(benign_values))
    c = float(np.median(malignant_values))
    mid = (a + c) / 2
    return FuzzyVariable(name, [FuzzySet("low", (0, 0, a, mid)),
                                FuzzySet("medium", (a, mid, c)),
                                FuzzySet("high", (mid, c, hi, hi))])


def nn_variable():
    return FuzzyVariable("nn", [FuzzySet("low", (0, 0, 0.25, 0.5)),
                                FuzzySet("medium", (0.25, 0.5, 0.75)),
                                FuzzySet("high", (0.5, 0.75, 1, 1))])


def risk_variable():
    return FuzzyVariable("risk", [FuzzySet("very low", (0, 0, 25)), FuzzySet("low", (0, 25, 50)),
                                  FuzzySet("medium", (25, 50, 75)), FuzzySet("high", (50, 75, 100)),
                                  FuzzySet("very high", (75, 100, 100))])


def build_rules(conflict_output="medium"):

    high_ev = Or(Is("wc", "high"), Is("wp", "high"), Is("mc", "high"))        
    strong_ev = And(Is("wc", "high"), Is("wp", "high"), Is("mc", "high"))     
    low_ev = And(Is("wc", "low"), Is("wp", "low"), Is("mc", "low"))           
    return [
        Rule(Is("nn", "low"), "low"),                                         
        Rule(Is("nn", "medium"), "medium"),                                   
        Rule(Is("nn", "high"), "high"),                                       
        Rule(And(Is("nn", "low"), low_ev), "very low"),                       
        Rule(And(Is("nn", "high"), strong_ev), "very high"),                  
        Rule(And(Is("nn", "medium"), strong_ev), "high"),                     
        Rule(And(Is("nn", "medium"), low_ev), "low"),                         
        Rule(And(Is("nn", "low"), strong_ev), conflict_output),               
        Rule(And(Is("nn", "high"), Not(high_ev)), "medium"),                  
    ]


def build_fuzzy_system(x_train, y_train, feature_names, conflict_output="medium"):
    inputs = [nn_variable()]
    for short, column in FEATURES.items():
        j = feature_names.index(column)
        values = x_train[:, j]
        inputs.append(feature_variable(short, values[y_train[:, 0] == 0], values[y_train[:, 0] == 1],
                                       hi=float(values.max()) * 2))
    return FuzzySystem(inputs, risk_variable(), build_rules(conflict_output))
