from pathlib import Path

import pytest
import tiktoken


@pytest.fixture
def truncate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "inference"))
    from tool_visit import truncate_to_tokens
    return truncate_to_tokens


def test_page_with_literal_token_example(truncate):
    text = "Documentation: <|endoftext|> is an example."
    encoding = tiktoken.get_encoding("cl100k_base")
    ids = encoding.encode(text, disallowed_special=())
    assert truncate(text, len(ids)) == text
    assert truncate(text, len(ids) - 1) == encoding.decode(ids[:-1])


def test_budget_inside_multibyte_character(truncate):
    text = "hello🙂 world"
    encoding = tiktoken.get_encoding("cl100k_base")
    limit = len(encoding.encode("hello🙂")) - 1
    assert truncate(text, limit) == "hello"
