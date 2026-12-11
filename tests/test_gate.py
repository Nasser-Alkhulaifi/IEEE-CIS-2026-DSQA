"""The lexical gate that applies the spotlight only to explanatory questions (paper Section III-C)."""
import pytest
from dsqa_spot import explanatory


@pytest.mark.parametrize("question", [
    "Why does ZeroDiff train a second representation generator?",
    "What is the purpose of the nitrogen hot trap?",
    "How does Bulyan differ from Krum?",
    "What are the advantages of the REVEL framework?",
])
def test_explanatory_questions_open_the_gate(question):
    assert explanatory(question)


@pytest.mark.parametrize("question", [
    "How many traps are installed in the lithium loop?",
    "Calculate the volume of the hall.",
    "What is the temperature of the cold trap?",
    "Which code was used for the activation calculation?",
])
def test_other_questions_keep_the_unchanged_path(question):
    assert not explanatory(question)
