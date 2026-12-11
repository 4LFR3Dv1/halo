"""Remove echoed context from a localized JavaScript or TypeScript replacement."""

import re


CONTEXT_HEADER = "\nCurrent surrounding code:\n"
SPAN_MARKER = "\n/* INSERT REPLACEMENT HERE */\n"
INSTRUCTION = "\nReturn only the replacement JavaScript or TypeScript lines."
FUNCTION_OPEN = re.compile(r"(?:export (?:default )?)?(?:async )?function\s*\*?\s*\w+\s*\(.*\)\s*\{")


def extract_span(prompt: str, source: str) -> str:
    """Use only the visible context and complete lines of the submitted source."""
    _, header, context = prompt.rpartition(CONTEXT_HEADER)
    if not header or not context.endswith(INSTRUCTION) or context.count(SPAN_MARKER) != 1:
        return source
    prefix, suffix = context.removesuffix(INSTRUCTION).split(SPAN_MARKER)
    before = [line.strip() for line in prefix.splitlines() if line.strip()]
    after = [line.strip() for line in suffix.splitlines() if line.strip()]
    lines = source.splitlines(keepends=True)
    significant = [(i, line.strip()) for i, line in enumerate(lines) if line.strip()]
    submitted = [line for _, line in significant]

    # A lone line is an opening anchor only if it declares a named function.
    first = 0
    for size in range(min(len(before), len(submitted) - 1), 0, -1):
        anchor = before[-size:]
        enough_context = FUNCTION_OPEN.fullmatch(anchor[0]) if size == 1 else any(
            re.search(r"[\w$]", line) for line in anchor
        )
        if enough_context and submitted[:size] == anchor:
            first = size
            break

    # Require a unique three-line continuation. Trailing echoed code may differ
    # after this anchor, for instance when the model regenerates its comments.
    last = len(submitted)
    anchor = after[:3]
    if len(anchor) == 3 and sum(bool(re.search(r"[\w$]", line)) for line in anchor) >= 2:
        matches = [i for i in range(first, last - len(anchor) + 1) if submitted[i:i + len(anchor)] == anchor]
        if matches == [first]:
            return source
        if len(matches) == 1:
            last = matches[0]

    start_line = significant[first - 1][0] + 1 if first else 0
    end_line = significant[last][0] if last < len(submitted) else len(lines)
    return "".join(lines[start_line:end_line])
