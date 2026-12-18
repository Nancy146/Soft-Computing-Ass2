"""Tests for hybrid/membership.py. Every expected number comes from the course material."""
import pytest
from hybrid.membership import FuzzySet


# ---- Lab 4, washing machine: dirt and fabric are trapezoids on 0..100 ----
DIRT = [FuzzySet("small", (0, 0, 20, 40)),
        FuzzySet("medium", (20, 40, 60, 80)),
        FuzzySet("large", (60, 80, 100, 100))]


def degrees(sets, x):
    return {s.name: s.membership(x) for s in sets}


def test_lab4_dirt_60():
    assert degrees(DIRT, 60) == {"small": 0.0, "medium": 1.0, "large": 0.0}


def test_lab4_fabric_25():
    # Lab 4 computes mu_soft(25) = 0.75 and mu_ordinary(25) = 0.25 from the line equations
    fabric = [FuzzySet("soft", (0, 0, 20, 40)),
              FuzzySet("ordinary", (20, 40, 60, 80)),
              FuzzySet("stiff", (60, 80, 100, 100))]
    d = degrees(fabric, 25)
    assert d["soft"] == pytest.approx(0.75)
    assert d["ordinary"] == pytest.approx(0.25)
    assert d["stiff"] == 0.0


# ---- Lab 4, wash time: triangular output sets on 0..60 and their centroids ----
WASH = {"very small": (0, 0, 15), "small": (0, 15, 30), "standard": (15, 30, 45),
        "large": (30, 45, 60), "very large": (45, 60, 60)}


@pytest.mark.parametrize("name, expected", [("very small", 5), ("small", 15), ("standard", 30),
                                            ("large", 45), ("very large", 55)])
def test_lab4_triangle_centroids(name, expected):
    assert FuzzySet(name, WASH[name]).centroid() == pytest.approx(expected)


# ---- Lecture 11, slide 8 and slide 27 ----
def test_lecture11_centroid_triangle_0_7_20():
    assert FuzzySet("t", (0, 7, 20)).centroid() == pytest.approx(9)


def test_lecture11_slide27_trapezoid_centroids():
    assert FuzzySet("C1", (0, 0, 30, 50)).centroid() == pytest.approx(20)
    assert FuzzySet("C2", (20, 40, 60, 80)).centroid() == pytest.approx(50)
    assert FuzzySet("C3", (50, 70, 100, 100)).centroid() == pytest.approx(80)


# ---- Lecture 11, slides 16-17: L1 goes through (0, 1) and (50, 0), mu(30) = 0.4 ----
def test_lecture11_line_equation_example():
    assert FuzzySet("L1", (0, 0, 50)).membership(30) == pytest.approx(0.4)


# ---- Lecture 11, medical example: L{0,0,50}, M{0,50,100}, H{50,100,100} ----
MED = [FuzzySet("L", (0, 0, 50)), FuzzySet("M", (0, 50, 100)), FuzzySet("H", (50, 100, 100))]


def test_medical_example_x1_30():
    d = degrees(MED, 30)
    assert d["L"] == pytest.approx(0.4) and d["M"] == pytest.approx(0.6) and d["H"] == 0.0


def test_medical_example_x2_80():
    d = degrees(MED, 80)
    assert d["L"] == 0.0 and d["M"] == pytest.approx(0.4) and d["H"] == pytest.approx(0.6)


def test_medical_example_x3_90():
    d = degrees(MED, 90)
    assert d["M"] == pytest.approx(0.2) and d["H"] == pytest.approx(0.8)


# ---- shape behaviour ----
def test_shoulders_are_one_at_the_edge_of_the_range():
    assert FuzzySet("left", (0, 0, 50)).membership(0) == 1.0
    assert FuzzySet("right", (50, 100, 100)).membership(100) == 1.0


def test_zero_outside_the_base():
    s = FuzzySet("t", (20, 40, 60))
    assert s.membership(10) == 0.0 and s.membership(70) == 0.0
    assert s.membership(20) == 0.0 and s.membership(60) == 0.0
    assert s.membership(40) == 1.0


def test_bad_points_are_rejected():
    with pytest.raises(ValueError):
        FuzzySet("bad", (10, 5, 20))
    with pytest.raises(ValueError):
        FuzzySet("bad", (1, 2))
