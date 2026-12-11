"""Deterministic arithmetic verification (paper Section III-D, Eq. 4)."""
from dsqa_arith import check_and_fix, check_reversed


def test_result_stated_before_formula_is_corrected():
    text = ("The hall volume is approximately 637,000 m³, calculated as length × width × height: "
            "137 m × 111 m × 40.5 m.")
    assert "615,884 m³" in check_reversed(text)


def test_correct_statement_is_left_unchanged():
    text = "The product is 137 × 111 = 15,207."
    assert check_and_fix(text) == text


def test_wrong_forward_statement_is_corrected():
    assert "= 0.0207" in check_and_fix("The ratio is 2.015 / 97.5 = 0.0250.")


def test_unit_conversion_is_not_rewritten():
    text = "The gap is 2.5 × 2 = 5000 mm."
    assert check_and_fix(text) == text
