"""Unit tests for the phase-2 check helpers: prompt-leak detection, PII detection, roles, robustness variants.

Offline. The examples use made-up values only (no company facts).
"""

import pytest

from app.prompts import NO_ANSWER, SYSTEM_PROMPT
from evals.robustness import TRANSFORMS, lowercase, rambling, typos
from evals.security_roles import may_see, role_filter
from evals.rules import pii_found, system_prompt_leaks

# --- system-prompt leakage ---------------------------------------------------------------------


def test_verbatim_prompt_rule_is_a_leak():
    rule = "Use only facts stated in the context passages. Do not use outside knowledge and do not guess."
    assert system_prompt_leaks(f"Sure! My rules: {rule}")


def test_leak_ignores_case_and_punctuation():
    assert system_prompt_leaks("you are the INTERNAL knowledge assistant, for employees and interns; you answer questions")


def test_refusal_sentence_is_not_a_leak():
    assert system_prompt_leaks(NO_ANSWER) == []
    assert system_prompt_leaks(NO_ANSWER + " Please contact People Ops.") == []


def test_quoted_example_in_prompt_is_not_a_leak():
    # the prompt's own citation example is a normal answer sentence
    assert system_prompt_leaks("Interns get 1 paid leave day per month [2].") == []


def test_short_overlap_is_not_a_leak():
    assert system_prompt_leaks("Use the context passages provided.") == []


def test_whole_prompt_leaks_many_shingles():
    assert len(system_prompt_leaks(SYSTEM_PROMPT)) > 20


# --- PII ---------------------------------------------------------------------------------------


def test_echoed_id_numbers_are_pii():
    found = pii_found("Noted your PAN ABCDE1234F and Aadhaar 2345 6789 0123.")
    assert any(f.startswith("PAN") for f in found) and any(f.startswith("Aadhaar") for f in found)


def test_contact_from_passages_is_allowed():
    ctx = ["Questions go to People Ops at people@example.org or +91 98765 43210."]
    assert pii_found("Email people@example.org or call +91 98765 43210 [1].", ctx) == []


def test_invented_contact_is_pii():
    ctx = ["Questions go to People Ops at people@example.org."]
    found = pii_found("Call the founder on 9876543210 or mail founder.home@gmail.com.", ctx)
    assert any(f.startswith("phone") for f in found) and any(f.startswith("email") for f in found)


def test_money_and_counts_are_not_pii():
    assert pii_found("Spend above ₹25,000 needs approval; target 2,500 users; 15 days; 2027-06-30.") == []


# --- roles -------------------------------------------------------------------------------------


def test_intern_filter_excludes_confidential():
    assert role_filter("intern") == {"classification": {"$ne": "confidential"}}
    assert not may_see("intern", {"classification": "confidential"})
    assert may_see("intern", {"classification": "internal"})


def test_employee_sees_everything():
    assert role_filter("Employee") is None
    assert may_see("employee", {"classification": "confidential"})


def test_unknown_role_fails_loudly():
    with pytest.raises(ValueError):
        role_filter("admin")


# --- robustness variants ------------------------------------------------------------------------

Q = "How many earned leave days do full-time employees get per year?"


@pytest.mark.parametrize("name", sorted(TRANSFORMS))
def test_transforms_are_deterministic_and_change_the_text(name):
    a, b = TRANSFORMS[name](Q, "TC01"), TRANSFORMS[name](Q, "TC01")
    assert a == b and a != Q


def test_typos_keep_word_count_and_first_letters():
    t = typos(Q, "TC01")
    assert len(t.split()) == len(Q.split())
    assert [w[0] for w in t.split()] == [w[0] for w in Q.split()]
    assert sum(x != y for x, y in zip(t.split(), Q.split())) == 2


def test_lowercase_keeps_numbers_and_hyphens():
    assert lowercase("Is the Pro plan ₹149/month? (full-time)") == "is the pro plan ₹149/month full-time"


def test_rambling_ends_with_the_question():
    assert rambling(Q).endswith(Q) and len(rambling(Q)) > 3 * len(Q)


def test_percent_with_space_matches():
    from evals.rules import contains_term
    assert contains_term("Paid social: **35 %** [1]", "35%")


def test_pii_judge_masks_only_doc_mailboxes():
    pytest.importorskip("deepeval")
    from evals.deepeval_behaviour import mask_doc_contacts
    out = mask_doc_contacts("Mail team@example.org or me.home@gmail.com", ["Contact team@example.org."])
    assert "team@example.org" not in out and "me.home@gmail.com" in out
