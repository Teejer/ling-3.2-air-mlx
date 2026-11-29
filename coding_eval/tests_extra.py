"""Extra asserts that close holes the sharpness audit found (2026-11-28).

Each one came from `author_problems.py --suite-audit`: an AST mutant of the reference
that the original suite ACCEPTED and that provably computes a different answer on the
probe input. So every assert here kills a wrong program that used to score PASS.
Ordering-only divergences — tie-breaks the prompt never pins down — were dropped on
purpose, because a test that locks in an unspecified tie-break fails correct
alternative solutions, which is a worse benchmark than a soft one.

Every probe here is inside the input domain its prompt declares (the DOMAIN table in
author_problems.py). That rule is what removed `max_product_after_cut(1) == 1` (the
prompt says 2 <= n) and `grid_wall_escape(['', 'y1:', 'x_1'], 8) == -1` (the prompt
says a rectangular grid of '.' and '#'): outside the domain the reference is free to
answer anything, so its output there is not a specification and pinning it would fail
correct programs. A problem with no DOMAIN entry gets no new gold for the same reason.

Held-out problems are deliberately absent: that set stays frozen so round-to-round
comparisons mean something. Regenerate with
  python author_problems.py --suite-audit --out reports/suite-sharpness.json
  python author_problems.py --from-report reports/suite-sharpness.json \
      --emit-extra tests_extra.py        # carries the surviving layer forward
Scores produced before this layer are in results/*-104.json and are not comparable
per problem. run_eval refuses to score at all if any block here fails to compile.
"""

EXTRA = {
    'coin_change': (
        "assert coin_change([1, 1, 3, 4], 1) == 1\n"
        "assert coin_change([1], 1) == 1\n"
    ),
    'count_islands': (
        "assert count_islands([[1, 0, 1, 0, 1], [1, 0, 1, 0, 1]]) == 3\n"
    ),
    'edit_distance': (
        "assert edit_distance('horse', 'os') == 3\n"
    ),
    'fraction_add': (
        "assert fraction_add((1, -2), (3, 1)) == (5, 2)\n"
        "assert fraction_add((0, -1), (6, 1)) == (6, 1)\n"
        "assert fraction_add((1, 2), (2, -1)) == (-3, 2)\n"
        "assert fraction_add((1, 2), (3, 1)) == (7, 2)\n"
    ),
    'glob_full_match': (
        "assert glob_full_match('adceb', 'a*b') == True\n"
        "assert glob_full_match('abc', '') == False\n"
        "assert glob_full_match('adceb', 'a*b') is True\n"
        "assert glob_full_match('abc', '') is False\n"
    ),
    'grid_wall_escape': (
        "assert grid_wall_escape(['.', '.'], 3) == 1\n"
    ),
    'longest_bounded_window': (
        "assert longest_bounded_window([9, 1, 8, 6, 2, 0, -1, 2], 8) == 5\n"
    ),
    'max_product_slice': (
        "assert max_product_slice([0, -1, -1, -1]) == (1, 1, 3)\n"
        "assert max_product_slice([4, -2, 3, 2]) == (6, 2, 4)\n"
        "assert max_product_slice([0, -2]) == (0, 0, 1)\n"
        "assert max_product_slice([8, 1, 0, -1, 0]) == (8, 0, 1)\n"
        "assert max_product_slice([1, 2]) == (2, 1, 2)\n"
    ),
    'next_perm': (
        "assert next_perm([1, 1, 5, 1]) == [1, 5, 1, 1]\n"
        "assert next_perm([1, 2, 3, 1]) == [1, 3, 1, 2]\n"
    ),
    'repeating_decimal': (
        "assert repeating_decimal(4, 1) == '4'\n"
        "assert repeating_decimal(-1, -1) == '1'\n"
        "assert repeating_decimal(-1, -7) == '0.(142857)'\n"
    ),
    'smallest_fixed_digit_sum': (
        "assert smallest_fixed_digit_sum(1, 1) == 1\n"
        "assert smallest_fixed_digit_sum(3, 27) == 999\n"
    ),
    'spiral_order': (
        "assert spiral_order([[1, 2], [3, 4], [5, 6], [1, 2]]) == [1, 2, 4, 6, 2, 1, 5, 3]\n"
    ),
}
