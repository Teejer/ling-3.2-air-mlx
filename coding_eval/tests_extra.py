"""Extra asserts that close holes the sharpness audit found (2026-11-28).

Each one came from `author_problems.py --suite-audit`: an AST mutant of the reference
that the original suite ACCEPTED and that provably computes a different answer on the
probe input. So every assert here kills a wrong program that used to score PASS.
Ordering-only divergences — tie-breaks the prompt never pins down — were dropped on
purpose, because a test that locks in an unspecified tie-break fails correct
alternative solutions, which is a worse benchmark than a soft one.

Held-out problems are deliberately absent: that set stays frozen so round-to-round
comparisons mean something. Regenerate with
  python author_problems.py --suite-audit --emit-extra tests_extra.py
Scores produced before this layer are in results/*-104.json and are not comparable
per problem.
"""

EXTRA = {
    'coin_change': (
        "assert coin_change([8, 0, 0], 4) == -1\n"
        "assert coin_change([1], 1) == 1\n"
    ),
    'count_grid_independent_sets': (
        "assert count_grid_independent_sets(9, 6) == 496827333\n"
    ),
    'count_islands': (
        "assert count_islands([[1, 0, 1, 0, 1], [1, 0, 1, 0, 1]]) == 3\n"
    ),
    'edit_distance': (
        "assert edit_distance('horse', 'os') == 3\n"
    ),
    'first_winning_subtraction_move': (
        "assert first_winning_subtraction_move(0, [2, 4, 0]) == -1\n"
    ),
    'fraction_add': (
        "assert fraction_add((1, 2), (3, 1)) == (7, 2)\n"
        "assert fraction_add((0, -1), (6, 1)) == (6, 1)\n"
        "assert fraction_add((1, 2), (2, -1)) == (-3, 2)\n"
    ),
    'glob_full_match': (
        "assert glob_full_match('ab', '*?*?* *?*?*') == False\n"
        "assert glob_full_match('abc', '') == False\n"
    ),
    'grid_keys_shortest_path': (
        "assert grid_keys_shortest_path(['', 'b,x,0', '1_b', ':-', 'a', 'ac-c,a-', ':_-', 'a_:yx_b', 'b0', '', 'aa.:b1b']) == -1\n"
    ),
    'grid_wall_escape': (
        "assert grid_wall_escape(['', 'y1:', 'x_1'], 8) == -1\n"
        "assert grid_wall_escape(['.', '.'], 3) == 1\n"
    ),
    'longest_bounded_window': (
        "assert longest_bounded_window([9, 1, 8, 6, 2, 0, -1, 2], 8) == 5\n"
    ),
    'max_product_after_cut': (
        "assert max_product_after_cut(1) == 1\n"
    ),
    'max_product_slice': (
        "assert max_product_slice([0, -1, -1, -1]) == (1, 1, 3)\n"
        "assert max_product_slice([4, -2, 3, 2]) == (6, 2, 4)\n"
        "assert max_product_slice([1, 2]) == (2, 1, 2)\n"
    ),
    'min_ragged_wrap': (
        "assert min_ragged_wrap(['c-:b', '_0y_c', '..,', '', 'a _.', 'bba,ca'], 8) == ['c-:b', '_0y_c', '.., ', 'a _.', 'bba,ca']\n"
    ),
    'minimum_max_lateness': (
        "assert minimum_max_lateness([(9, 2), (-2, 2), (0, 3), (0, -1), (0, -3)]) == 5\n"
    ),
    'next_perm': (
        "assert next_perm([1, 2, 3, 1]) == [1, 3, 1, 2]\n"
    ),
    'repeating_decimal': (
        "assert repeating_decimal(4, 1) == '4'\n"
        "assert repeating_decimal(-1, -1) == '1'\n"
        "assert repeating_decimal(-1, -7) == '0.(142857)'\n"
    ),
    'restore_ips': (
        "assert restore_ips('25525511135 25525511135') == []\n"
    ),
    'smallest_fixed_digit_sum': (
        "assert smallest_fixed_digit_sum(1, 1) == 1\n"
        "assert smallest_fixed_digit_sum(3, 27) == 999\n"
    ),
    'spiral_order': (
        "assert spiral_order([[1, 2], [3, 4], [5, 6], [1, 2]]) == [1, 2, 4, 6, 2, 1, 5, 3]\n"
        "assert spiral_order([[], [-2, -2, -1], [-1, 9, -1, -1], [0, 0, -1, -1], [5, 0, 0]]) == []\n"
    ),
}
