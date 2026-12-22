import unittest

# Importing this module must work without the optional groq package.
from solver.rules.llm_solver import grid_to_str, str_to_grid, validate_grid


class TestGridParsing(unittest.TestCase):
    def test_round_trip(self):
        grid = [[1, 2], [3, 4]]
        self.assertEqual(str_to_grid(grid_to_str(grid)), grid)

    def test_parses_noisy_text(self):
        self.assertEqual(str_to_grid('1 2\n3 4\n'), [[1, 2], [3, 4]])

    def test_empty_text_returns_none(self):
        self.assertIsNone(str_to_grid('no digits here'))


class TestValidateGrid(unittest.TestCase):
    def test_valid_grid(self):
        self.assertTrue(validate_grid([[1, 2], [3, 4]], (2, 2)))

    def test_wrong_shape_rejected(self):
        self.assertFalse(validate_grid([[1, 2]], (2, 2)))

    def test_ragged_grid_rejected(self):
        self.assertFalse(validate_grid([[1], [2, 3]]))

    def test_color_outside_arc_range_rejected(self):
        self.assertFalse(validate_grid([[10]]))
        self.assertFalse(validate_grid([[-1]]))


if __name__ == '__main__':
    unittest.main()
