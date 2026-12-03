from srr.grading import extract_boxed, gsm8k_correct, math_correct, normalize_math
from srr.rewards import accuracy, budget_from_prompt, format_ok, l1_max


def test_extract_boxed_nested():
    assert extract_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert extract_boxed("no box") is None


def test_gsm8k():
    assert gsm8k_correct("The total is 1,234 dollars.", "1234")
    assert gsm8k_correct(r"answer \boxed{18}", "18")
    assert gsm8k_correct("#### 72", "72")
    assert not gsm8k_correct("I think 17", "18")


def test_math():
    assert math_correct(r"\boxed{\dfrac{1}{2}}", r"\frac{1}{2}")
    assert math_correct(r"\boxed{0.5}", "0.5")
    assert math_correct(r"\boxed{\frac12}", r"\frac{1}{2}")
    assert math_correct(r"\boxed{90^\circ}", "90")
    assert not math_correct(r"\boxed{3}", "4")
    assert not math_correct("3", "3")  # no boxed answer
    assert normalize_math(r"\text{(A)}") == "(A)"


def test_rewards():
    assert accuracy(r"\boxed{4}", "4") == 1.0
    assert format_ok("x") == 0.0
    assert budget_from_prompt("Q. Think for 512 tokens.") == 512
    assert l1_max(1.0, 512, 512) == 0.5
    assert l1_max(1.0, 0, 4000) == 1.0
    assert l1_max(0.0, 10, 512) == 0.0
