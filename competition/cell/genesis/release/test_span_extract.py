import unittest

from span_extract import extract_span


def visible_context(prefix, suffix):
    return (
        f"Repair the selected lines.\nCurrent surrounding code:\n{prefix}"
        f"\n/* INSERT REPLACEMENT HERE */\n{suffix}"
        "\nReturn only the replacement JavaScript or TypeScript lines."
    )


class SpanExtractionTest(unittest.TestCase):
    def setUp(self):
        self.prefix = "const config = {};\nfunction parse(input) {\n"
        self.suffix = "    const entries = split(input);\n    record(entries);\n    return entries;\n}\n"
        self.replacement = "    if (!input) return [];\n"
        self.prompt = visible_context(self.prefix, self.suffix)

    def test_replacement_and_empty_are_preserved(self):
        self.assertEqual(extract_span(self.prompt, self.replacement), self.replacement)
        self.assertEqual(extract_span(self.prompt, ""), "")

    def test_aligned_prefix_declaration_is_removed(self):
        source = "function parse(input) {\n" + self.replacement
        self.assertEqual(extract_span(self.prompt, source), self.replacement)

    def test_aligned_suffix_with_changed_tail_is_removed(self):
        source = self.replacement + self.suffix.rsplit("}", 1)[0] + "}\n// regenerated\n"
        self.assertEqual(extract_span(self.prompt, source), self.replacement)

    def test_both_anchors(self):
        source = self.prefix + self.replacement + self.suffix
        self.assertEqual(extract_span(self.prompt, source), self.replacement)

    def test_repeated_suffix_is_ambiguous(self):
        source = self.replacement + self.suffix + self.suffix
        self.assertEqual(extract_span(self.prompt, source), source)

    def test_short_suffix_is_ambiguous(self):
        source = self.replacement + "}\n"
        self.assertEqual(extract_span(visible_context(self.prefix, "}\n"), source), source)

    def test_context_without_replacement_is_preserved(self):
        source = self.prefix + self.suffix
        self.assertEqual(extract_span(self.prompt, source), source)

    def test_different_prompt_is_preserved(self):
        self.assertEqual(extract_span("Return the whole file.", self.suffix), self.suffix)


if __name__ == "__main__":
    unittest.main()
