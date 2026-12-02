"""MATH-500 answer extraction and equivalence: hand-written correct, incorrect and unparseable
samples (D-042)."""

from homog.verify.config import MathSettings
from homog.verify.math_answer import answer_is, canonical, extract_answer, last_boxed
from homog.verify.math_check import MathJob, check
from homog.verify.math_verifier import MathVerifier
from verify_fixtures import gen_record, graded, math_prompt


def test_last_boxed_balances_braces_and_takes_the_final_box() -> None:
    assert last_boxed("so \\boxed{\\frac{1}{2}} done") == "\\frac{1}{2}"
    assert last_boxed("first \\boxed{3}, final \\boxed{\\{1, 2\\}}") == "\\{1, 2\\}"
    assert last_boxed("\\fbox{7}") == "7"
    assert last_boxed("answer: \\boxed 5$.") == "5"
    assert last_boxed("\\boxed {x+1}") == "x+1"
    assert last_boxed("no box here") is None
    # An unterminated final box (truncation) gives no answer, not an earlier intermediate one.
    assert last_boxed("step \\boxed{2} then \\boxed{\\frac{1}{") is None
    assert last_boxed("\\boxedx") is None


def test_answer_is_patterns() -> None:
    assert answer_is("Thus, the answer is $\\frac{3}{4}$.") == "\\frac{3}{4}"
    minerva = "Final Answer: The final answer is $12$. I hope it is correct."
    assert answer_is(minerva) == "12"
    assert answer_is("**Final answer:** 3.5.") == "3.5"
    assert answer_is("The answer is:\n\n\\[ x = 7 \\]") == "x = 7"
    assert answer_is("so the answer is $12 - 4") == "12 - 4"  # unclosed math (truncated)
    assert answer_is("We need an answer.") is None


def test_extract_answer_prefers_the_last_box() -> None:
    e = extract_answer("The answer is 4, so \\boxed{5}.")
    assert (e.answer, e.method) == ("5", "boxed")
    e = extract_answer("Therefore the answer is 4.")
    assert (e.answer, e.method) == ("4", "answer_is")
    e = extract_answer("I could not finish the computation because")
    assert (e.answer, e.method, e.failed) == (None, None, True)


def test_canonical_forms() -> None:
    assert canonical("$\\dfrac{1}{2}$.") == canonical("\\frac{1}{2}")
    assert canonical("\\left( 3, \\frac{\\pi}{2} \\right)") == "(3,\\frac{\\pi}{2})"
    assert canonical("10\\%") == "10"
    assert canonical("90^\\circ") == "90"
    assert canonical("\\text{Evelyn}") == "Evelyn"


def test_equivalence_with_math_verify() -> None:
    def same(gold: str, answer: str) -> bool:
        return check(MathJob(gold, answer)).equivalent

    assert same("\\frac{1}{2}", "0.5") and same("\\frac{1}{2}", "\\dfrac12")
    assert same("6 - 5i", "-5i+6") and same("x^2+7x+10", "(x+2)(x+5)")
    assert same("1,-2", "-2, 1") and same("\\text{(C)}", "C") and same("5", "x = 5")
    assert not same("\\frac{1}{2}", "\\frac{1}{3}")
    assert not same("[-2,7]", "(-2,7)")
    assert not same("\\text{Evelyn}", "Bob")
    assert check(MathJob("2", "2")).match == "string"


def test_math_verifier_correct_incorrect_and_unparseable() -> None:
    p = math_prompt(answer="\\frac{1}{2}")
    texts = [
        "Half of one is $\\boxed{\\dfrac{1}{2}}$.",  # correct, different form
        "So the answer is 0.5.",  # correct, stated
        "The result is \\boxed{\\frac{1}{3}}.",  # incorrect
        "Let me think about this problem step by step. First",  # unparseable: no final answer
        "Half of one is $\\boxed{\\dfrac{1}{2}}$.",  # duplicate of the first
    ]
    records = [gen_record("math500", p.id, t, i) for i, t in enumerate(texts)]
    v = MathVerifier(MathSettings(), workers=0)
    out = v.verify(graded(records), {p.id: p})
    assert [j.outcome for j in out] == ["pass", "pass", "wrong_answer", "no_answer", "pass"]
    assert [j.extraction_method for j in out] == ["boxed", "answer_is", "boxed", None, "boxed"]
    assert [j.cache_hit for j in out] == [False, False, False, False, True]
    assert out[0].extracted == "\\dfrac{1}{2}" and out[0].expected == "\\frac{1}{2}"
    assert (out[0].match, out[1].match) == ("string", "math_verify")  # \dfrac == \frac as text
    v.close()
