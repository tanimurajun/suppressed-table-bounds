import unittest

import numpy as np

from suppressed_table_bounds import allocation_bounds, rate_bounds


class RateBoundsTests(unittest.TestCase):
    def test_worked_example_covers_every_pair_with_the_published_total(self):
        seen = []

        def check_cases(completed):
            seen.extend(map(tuple, completed[:, -2:]))
            return {"total": completed.sum(axis=1)}

        result = allocation_bounds(
            [10, 8, 12, 9, None, None],
            total=44,
            suppressed=[False, False, False, False, True, True],
            evaluate=check_cases,
        )
        expected = {(e, f) for e in range(1, 6) for f in range(1, 6) if e + f == 5}
        self.assertEqual(set(seen), expected)
        self.assertEqual(result.n_allocations, len(expected))
        self.assertEqual(result.bounds["total"], (44, 44))

    def test_custom_statistic_uses_completed_integer_tables_in_input_order(self):
        def count_range(completed):
            self.assertEqual(completed.dtype, np.int64)
            np.testing.assert_array_equal(completed[:, 1], [3] * len(completed))
            return {"range": np.ptp(completed, axis=1)}

        result = allocation_bounds(
            [None, 3, None],
            total=9,
            suppressed=[True, False, True],
            evaluate=count_range,
        )
        self.assertEqual(result.n_allocations, 5)
        self.assertEqual(result.bounds["range"], (0, 4))

    def test_custom_statistic_can_count_some_cases_as_undefined(self):
        result = allocation_bounds(
            [None, None, 0],
            total=3,
            suppressed=[True, True, False],
            evaluate=lambda counts: {"example": np.where(counts[:, 0] == 1, np.nan, 3)},
        )
        self.assertEqual(result.bounds["example"], (3, 3))
        self.assertEqual(result.undefined["example"], 1)

    def test_custom_statistic_must_return_one_value_per_case(self):
        with self.assertRaisesRegex(ValueError, "one value per case"):
            allocation_bounds(
                [None, None, 0],
                total=3,
                suppressed=[True, True, False],
                evaluate=lambda counts: {"example": counts.sum()},
            )

    def test_six_areas(self):
        result = rate_bounds(
            [10, 8, 12, 9, None, np.nan],
            population=[100_000, 100_000, 100_000, 100_000, 25_000, 50_000],
            total=44,
            suppressed=[False, False, False, False, True, True],
        )
        self.assertEqual(result.n_allocations, 4)
        np.testing.assert_allclose(
            result.bounds["gini"], [0.11635220125786164, 0.24269005847953215]
        )
        np.testing.assert_allclose(result.bounds["p90_p10"], [11 / 7, 14 / 5])
        np.testing.assert_allclose(
            result.bounds["cv"], [0.21094980919809336, 0.4455587754105366]
        )
        self.assertEqual(result.bounds["s80_s20"], (2, 8))
        self.assertFalse(any(result.undefined.values()))

    def test_complete_rates_give_point_bounds_and_can_have_an_infinite_ratio(self):
        result = rate_bounds(
            [0, 0, 10], population=[100, 100, 100], total=10, suppressed=[False] * 3
        )
        self.assertEqual(result.n_allocations, 1)
        self.assertEqual(result.bounds["p90_p10"], (np.inf, np.inf))
        self.assertEqual(result.bounds["s80_s20"], (np.inf, np.inf))
        np.testing.assert_allclose(result.bounds["gini"], [2 / 3, 2 / 3])

    def test_zero_to_zero_ratio_is_undefined(self):
        result = rate_bounds(
            [10] + [0] * 10, population=[100] * 11, total=10, suppressed=[False] * 11
        )
        self.assertIsNone(result.bounds["p90_p10"])
        self.assertEqual(result.undefined["p90_p10"], 1)
        self.assertEqual(result.bounds["s80_s20"], (np.inf, np.inf))

    def test_more_than_two_suppressed_cells(self):
        result = rate_bounds(
            [6, None, None, None],
            population=[100] * 4,
            total=10,
            suppressed=[False, True, True, True],
        )
        self.assertEqual(result.n_allocations, 3)
        np.testing.assert_allclose(result.bounds["gini"], [0.4, 0.4])

    def test_inconsistent_and_intractable_tables(self):
        with self.assertRaisesRegex(ValueError, "positive count"):
            rate_bounds(
                [10, None], population=[100, 50], total=10, suppressed=[False, True]
            )
        with self.assertRaisesRegex(ValueError, "nonnegative integers"):
            rate_bounds(
                [10, None], population=[100, 50], total=11, suppressed=[False, False]
            )
        with self.assertRaisesRegex(ValueError, "five million cases"):
            rate_bounds(
                [0] + [None] * 8,
                population=[100] * 9,
                total=100,
                suppressed=[False] + [True] * 8,
            )

    def test_fully_suppressed_table_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError, "At least one cell must have a published count"
        ):
            rate_bounds(
                [None, None], population=[100, 100], total=4, suppressed=[True, True]
            )


if __name__ == "__main__":
    unittest.main()
