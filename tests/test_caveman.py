from srr.caveman import filler_ratio


def test_notes_score_zero():
    assert filler_ratio("Charleston 4*20=80. Toulouse 2*80=160. Total 260.") == 0.0


def test_sentence_scores_high():
    assert filler_ratio("First, we need to calculate the number of sheep in Charleston.") > 0.5


def test_latex_commands_ignored():
    assert filler_ratio(r"\frac{3}{4} \times 8 = \boxed{6}") == 0.0


def test_empty():
    assert filler_ratio("") == 0.0
