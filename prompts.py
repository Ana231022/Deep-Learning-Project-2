"""Fixed prompt templates. A run picks ONE template and records it in its adapter folder,
so inference always uses the exact template the adapter was trained with.
Templates depend only on the expression (never on row id or difficulty), as the rules require."""
from reward import messages as _starter_messages

# v2 adds a worked format: one operation per line, and splitting multi-digit multiplication
# into tens + ones. The example expressions do not appear in train/validation/test.
_V2 = (
    "Calculate {expr}. Use standard order of operations: brackets first, then multiplication, "
    "then addition and subtraction from left to right.\n"
    "Write one step per line. Split a multiplication by a two-digit number into tens and ones.\n"
    "End with a separate line FINAL: followed by the integer answer.\n\n"
    "Example for 23 * 14 - 37:\n"
    "23 * 14 = 23 * 10 + 23 * 4 = 230 + 92 = 322\n"
    "322 - 37 = 285\n"
    "FINAL: 285\n\n"
    "Example for (43 - 17) * 6:\n"
    "43 - 17 = 26\n"
    "26 * 6 = 156\n"
    "FINAL: 156"
)

# v3 writes the tens/ones split as separate one-operation lines, so every step is a
# one-digit-by-two-digit product or an addition, which the model already does reliably.
_V3 = (
    "Calculate {expr}. Use standard order of operations: brackets first, then multiplication, "
    "then addition and subtraction from left to right.\n"
    "Write one calculation per line. To multiply two two-digit numbers, multiply by the tens "
    "and by the ones on separate lines, then add the two results.\n"
    "End with a separate line FINAL: followed by the integer answer.\n\n"
    "Example for 23 * 14 - 37:\n"
    "23 * 10 = 230\n"
    "23 * 4 = 92\n"
    "230 + 92 = 322\n"
    "322 - 37 = 285\n"
    "FINAL: 285\n\n"
    "Example for (43 - 17) * 6:\n"
    "43 - 17 = 26\n"
    "26 * 6 = 156\n"
    "FINAL: 156\n\n"
    "Example for 25 + 8 * 7:\n"
    "8 * 7 = 56\n"
    "25 + 56 = 81\n"
    "FINAL: 81"
)

# v4 = v3 + subtract a two-digit number as tens then ones, and no commas in numbers.
_V4 = (
    "Calculate {expr}. Use standard order of operations: brackets first, then multiplication, "
    "then addition and subtraction from left to right.\n"
    "Write one calculation per line. To multiply two two-digit numbers, multiply by the tens "
    "and by the ones on separate lines, then add the two results. To subtract a two-digit number "
    "from a larger number, subtract the tens and then the ones on separate lines. "
    "Write numbers without commas.\n"
    "End with a separate line FINAL: followed by the integer answer.\n\n"
    "Example for 23 * 14 - 37:\n"
    "23 * 10 = 230\n"
    "23 * 4 = 92\n"
    "230 + 92 = 322\n"
    "322 - 30 = 292\n"
    "292 - 7 = 285\n"
    "FINAL: 285\n\n"
    "Example for (43 - 17) * 6:\n"
    "43 - 17 = 26\n"
    "26 * 6 = 156\n"
    "FINAL: 156\n\n"
    "Example for 25 + 8 * 7:\n"
    "8 * 7 = 56\n"
    "25 + 56 = 81\n"
    "FINAL: 81"
)

# v5 = v4 + the tens product goes through a one-digit product first (67 * 7 = 469, then 67 * 70 = 4690).
_V5 = (
    "Calculate {expr}. Use standard order of operations: brackets first, then multiplication, "
    "then addition and subtraction from left to right.\n"
    "Write one calculation per line. To multiply two two-digit numbers, first multiply by the tens digit, "
    "then write that times ten, then multiply by the ones digit, then add the two results. "
    "To subtract a two-digit number from a larger number, subtract the tens and then the ones on separate lines. "
    "Write numbers without commas.\n"
    "End with a separate line FINAL: followed by the integer answer.\n\n"
    "Example for 23 * 34 - 37:\n"
    "23 * 3 = 69\n"
    "23 * 30 = 690\n"
    "23 * 4 = 92\n"
    "690 + 92 = 782\n"
    "782 - 30 = 752\n"
    "752 - 7 = 745\n"
    "FINAL: 745\n\n"
    "Example for (43 - 17) * 6:\n"
    "43 - 17 = 26\n"
    "26 * 6 = 156\n"
    "FINAL: 156\n\n"
    "Example for 25 + 8 * 7:\n"
    "8 * 7 = 56\n"
    "25 + 56 = 81\n"
    "FINAL: 81"
)

def messages(expression, version='v1'):
    if version == 'v1':
        return _starter_messages(expression)          # the starter's prompt, unchanged
    if version == 'v2':
        return [{'role': 'user', 'content': _V2.format(expr=expression)}]
    if version == 'v5':
        return [{'role': 'user', 'content': _V5.format(expr=expression)}]
    if version == 'v4':
        return [{'role': 'user', 'content': _V4.format(expr=expression)}]
    if version == 'v3':
        return [{'role': 'user', 'content': _V3.format(expr=expression)}]
    raise ValueError(f'unknown prompt version {version!r}')

VERSIONS = ('v1', 'v2', 'v3', 'v4', 'v5')