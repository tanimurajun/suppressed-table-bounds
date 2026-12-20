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

    def test_one_suppressed_count_can_exceed_the_threshold(self):
        result = rate_bounds(
            [10, None], population=[1, 2], total=30, suppressed=[False, True]
        )
        self.assertEqual(result.n_allocations, 1)
        self.assertEqual(result.bounds["gini"], (0, 0))

    def test_invalid_inputs(self):
        for counts, mask, population in [
            ([True, None], [False, True], [1, 2]),
            ([1.5, None], [False, True], [1, 2]),
            ([np.nan, None], [False, True], [1, 2]),
            ([1, 0], [False, True], [1, 2]),
            ([1, None], [0, 1], [1, 2]),
            ([1, None], [False, True], [1, 0]),
            ([1, None], [False, True], [np.inf, 2]),
        ]:
            with self.subTest(counts=counts, mask=mask, population=population):
                with self.assertRaises(ValueError):
                    rate_bounds(counts, total=3, suppressed=mask, population=population)

    def test_bounds_across_batches(self):
        result = allocation_bounds(
            [0, None, None], total=5001, suppressed=[False, True, True],
            evaluate=lambda rows: {"first": rows[:, 1]},
        )
        self.assertEqual(result.n_allocations, 5000)
        self.assertEqual(result.bounds["first"], (1, 5000))

    def test_gini_against_pairwise_differences(self):
        population = np.array([10, 1, 5, 3])
        values = []
        for a in range(1, 8):
            for b in range(1, 8 - a):
                rates = np.array([7, a, b, 8 - a - b]) / population
                diff = np.abs(rates[:, None] - rates).sum()
                values.append(diff / (2 * len(rates) * rates.sum()))
        result = rate_bounds(
            [7, None, None, None], total=15, population=population,
            suppressed=[False, True, True, True],
        )
        self.assertEqual(result.n_allocations, len(values))
        np.testing.assert_allclose(result.bounds["gini"], [min(values), max(values)])


if __name__ == "__main__":
    unittest.main()
