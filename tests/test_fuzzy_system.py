"""Tests for the fuzzy engine. Expected numbers come from Lab 4 (washing machine) and Lecture 11."""
import pytest

from hybrid import defuzzify
from hybrid.fuzzy_system import FuzzySystem, FuzzyVariable
from hybrid.membership import FuzzySet
from hybrid.rules import And, Is, Not, Or, Rule


def washing_machine():
    dirt = FuzzyVariable("dirt", [FuzzySet("small", (0, 0, 20, 40)), FuzzySet("medium", (20, 40, 60, 80)),
                                  FuzzySet("large", (60, 80, 100, 100))])
    fabric = FuzzyVariable("fabric", [FuzzySet("soft", (0, 0, 20, 40)), FuzzySet("ordinary", (20, 40, 60, 80)),
                                      FuzzySet("stiff", (60, 80, 100, 100))])
    wash = FuzzyVariable("wash", [FuzzySet("very small", (0, 0, 15)), FuzzySet("small", (0, 15, 30)),
                                  FuzzySet("standard", (15, 30, 45)), FuzzySet("large", (30, 45, 60)),
                                  FuzzySet("very large", (45, 60, 60))])
    rules = [
        Rule(And(Is("dirt", "small"), Is("fabric", "soft")), "very small"),
        Rule(And(Is("dirt", "medium"), Is("fabric", "ordinary")), "standard"),
        Rule(Or(And(Is("dirt", "small"), Not(Is("fabric", "soft"))),
                And(Is("dirt", "medium"), Is("fabric", "soft"))), "small"),
        Rule(And(Is("dirt", "medium"), Is("fabric", "stiff")), "large"),
        Rule(And(Is("dirt", "large"), Not(Is("fabric", "soft"))), "very large"),
        Rule(And(Is("dirt", "large"), Is("fabric", "soft")), "standard"),
    ]
    return FuzzySystem([dirt, fabric], wash, rules)


LAB_INPUT = {"dirt": 60, "fabric": 25}


def test_lab4_rule_strengths():
    # Lab 4 step 2: R1 0, R2 0.25, R3 0.75, R4 0, R5 0, R6 0
    result = washing_machine().infer(LAB_INPUT)
    assert result.rule_strengths == pytest.approx([0, 0.25, 0.75, 0, 0, 0])


def test_lab4_aggregation_takes_max_of_r2_and_r6():
    out = washing_machine().infer(LAB_INPUT).output_strengths
    assert out == pytest.approx({"very small": 0, "small": 0.75, "standard": 0.25, "large": 0, "very large": 0})


def test_lab4_weighted_average_is_18_75():
    assert washing_machine().predict(LAB_INPUT, "weighted_average") == pytest.approx(18.75)


def test_lab4_centroid_is_19_34():
    assert washing_machine().predict(LAB_INPUT, "centroid") == pytest.approx(19.34, abs=0.01)


def test_lab4_mean_of_max_is_15():
    assert washing_machine().predict(LAB_INPUT, "mean_of_max") == pytest.approx(15, abs=0.01)


def test_lecture11_slide27_weighted_average_is_65():
    sets = {"C1": FuzzySet("C1", (0, 0, 30, 50)), "C2": FuzzySet("C2", (20, 40, 60, 80)),
            "C3": FuzzySet("C3", (50, 70, 100, 100))}
    assert defuzzify.weighted_average(sets, {"C1": 0.1, "C2": 0.2, "C3": 0.5}) == pytest.approx(65)


def test_no_rule_fired_gives_none():
    sets = {"a": FuzzySet("a", (0, 1, 2))}
    assert defuzzify.weighted_average(sets, {"a": 0.0}) is None
    assert defuzzify.centroid(sets, {"a": 0.0}, 0, 2) is None
    assert defuzzify.mean_of_max(sets, {"a": 0.0}, 0, 2) is None


def test_typo_in_a_rule_is_caught():
    dirt = FuzzyVariable("dirt", [FuzzySet("small", (0, 0, 50))])
    out = FuzzyVariable("out", [FuzzySet("low", (0, 0, 10))])
    with pytest.raises(ValueError):
        FuzzySystem([dirt], out, [Rule(Is("dirt", "smal"), "low")])
    with pytest.raises(ValueError):
        FuzzySystem([dirt], out, [Rule(Is("dirt", "small"), "hihg")])


def test_operators():
    degrees = {"x": {"a": 0.3, "b": 0.8}}
    assert And(Is("x", "a"), Is("x", "b")).degree(degrees) == 0.3      # min
    assert Or(Is("x", "a"), Is("x", "b")).degree(degrees) == 0.8       # max
    assert Not(Is("x", "a")).degree(degrees) == pytest.approx(0.7)     # 1 - x
