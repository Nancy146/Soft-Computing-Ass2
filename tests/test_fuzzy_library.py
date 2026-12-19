"""Checks that scikit-fuzzy, set up the way hybrid/wdbc_fuzzy.py sets it up, reproduces the Lab 4 washing machine."""
import numpy as np
import pytest
import skfuzzy as fuzz
from skfuzzy import control as ctrl

from hybrid.wdbc_fuzzy import add_sets


def washing_machine(method):
    dirt = ctrl.Antecedent(np.linspace(0, 100, 1001), "dirt")
    fabric = ctrl.Antecedent(np.linspace(0, 100, 1001), "fabric")
    wash = ctrl.Consequent(np.linspace(0, 60, 601), "wash", defuzzify_method=method)
    add_sets(dirt, {"small": (0, 0, 20, 40), "medium": (20, 40, 60, 80), "large": (60, 80, 100, 100)})
    add_sets(fabric, {"soft": (0, 0, 20, 40), "ordinary": (20, 40, 60, 80), "stiff": (60, 80, 100, 100)})
    add_sets(wash, {"very small": (0, 0, 15), "small": (0, 15, 30), "standard": (15, 30, 45),
                    "large": (30, 45, 60), "very large": (45, 60, 60)})
    rules = [
        ctrl.Rule(dirt["small"] & fabric["soft"], wash["very small"]),
        ctrl.Rule(dirt["medium"] & fabric["ordinary"], wash["standard"]),
        ctrl.Rule((dirt["small"] & ~fabric["soft"]) | (dirt["medium"] & fabric["soft"]), wash["small"]),
        ctrl.Rule(dirt["medium"] & fabric["stiff"], wash["large"]),
        ctrl.Rule(dirt["large"] & ~fabric["soft"], wash["very large"]),
        ctrl.Rule(dirt["large"] & fabric["soft"], wash["standard"]),
    ]
    sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))
    sim.input["dirt"], sim.input["fabric"] = 60, 25
    sim.compute()
    return sim, rules, fabric, float(sim.output["wash"])


def test_lab4_membership_degrees():
    _, _, fabric, _ = washing_machine("centroid")
    degree = lambda label: float(fuzz.interp_membership(fabric.universe, fabric[label].mf, 25))
    assert degree("soft") == pytest.approx(0.75) and degree("ordinary") == pytest.approx(0.25)
    assert degree("stiff") == 0.0


def test_lab4_rule_strengths():
    sim, rules, _, _ = washing_machine("centroid")
    strengths = [float(r.aggregate_firing[sim]) for r in rules]
    assert strengths == pytest.approx([0, 0.25, 0.75, 0, 0, 0])      # R1..R6 in Lab 4


def test_lab4_centroid_is_19_34():
    assert washing_machine("centroid")[3] == pytest.approx(19.34, abs=0.01)


def test_lab4_mean_of_max_is_15():
    assert washing_machine("mom")[3] == pytest.approx(15, abs=0.01)
