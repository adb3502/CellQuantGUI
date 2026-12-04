"""Rules the live smoke showed the prompt must state (batch F)."""
from cellquant.ai.prompt import core_rules


def test_no_markdown_tables_or_headings():
    """The live test connection answered a set-up question with a markdown table, which the panel's safe
    formatter (paragraphs, lists, inline code, bold, italics) shows as raw pipes."""
    text = core_rules()
    assert "No tables, headings or horizontal rules" in text
