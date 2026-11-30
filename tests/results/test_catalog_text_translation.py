"""Lexical boundary regressions for editable catalog translation (#1531)."""

import pytest

from pyrite._cxr_vocabulary import translate_catalog_text


def test_comments_and_escaped_values_survive_key_translation():
    text = (
        '[profiles."n_electrons"]\n'
        'description = "a \\"quoted\\" n_electrons = 99"\n'
        "'cxr_histories' = 7\n"
        "# n_electrons = 99"
    )
    expected = text.replace("'cxr_histories' = 7", "'n_electrons' = 7")
    assert translate_catalog_text(text) == expected
    assert translate_catalog_text(expected, canonical=True) == text


@pytest.mark.parametrize("quote", ["'", '"'])
def test_removed_keys_are_not_interpreted_as_string_contents(quote):
    literal = f"description = {quote}block_electrons = 7{quote}\n"
    assert translate_catalog_text(literal) == literal
    with pytest.raises(ValueError, match=r"block_electrons.*removed.*delete it"):
        translate_catalog_text(f"{quote}block_electrons{quote} = 7")
