# evaluation/test_meta_conversation.py
from chat.chat_handler import is_meta_conversation_question, answer_meta_conversation_question

turns = [
    {"question": "What is Heart Attack? How to treat this?",
     "answer": "A heart attack, also known as myocardial infarction, occurs when..."},
    {"question": "How to control blood pressure naturally?",
     "answer": "Controlling blood pressure naturally involves lifestyle modifications..."},
]

def test_meta_detection():
    assert is_meta_conversation_question("Provide me the generated answer of the first question.")
    assert is_meta_conversation_question("What was the previous question?")
    assert not is_meta_conversation_question("What is a stroke?")  # must NOT trigger

def test_meta_answer_by_ordinal():
    result = answer_meta_conversation_question(
        "Provide me the generated answer of the first question.", turns
    )
    assert result == turns[0]["answer"]