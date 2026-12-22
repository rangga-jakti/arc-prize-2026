import unittest

from solver.rules.transformations import (
    TRANSFORM_REGISTRY,
    fill_enclosed,
    flip_horizontal,
    most_common_color,
    recolor,
    rotate_90,
    scale_up,
    swap_colors,
    tile_repeat,
)

GRID = [[1, 2], [3, 4]]


class TestGeometric(unittest.TestCase):
    def test_rotate_90_counterclockwise(self):
        self.assertEqual(rotate_90(GRID), [[2, 4], [1, 3]])

    def test_flip_horizontal(self):
        self.assertEqual(flip_horizontal(GRID), [[2, 1], [4, 3]])

    def test_tile_repeat(self):
        self.assertEqual(tile_repeat([[1]], 2, 3), [[1, 1, 1], [1, 1, 1]])

    def test_tile_repeat_rejects_zero_dimension(self):
        with self.assertRaises(ValueError):
            tile_repeat(GRID, 0, 2)

    def test_scale_up(self):
        self.assertEqual(scale_up([[1, 2]], 2), [[1, 1, 2, 2], [1, 1, 2, 2]])

    def test_scale_up_rejects_zero_factor(self):
        with self.assertRaises(ValueError):
            scale_up(GRID, 0)


class TestColor(unittest.TestCase):
    def test_recolor_does_not_chain(self):
        # 1 -> 2 and 2 -> 3 must apply to the original grid, not cascade.
        self.assertEqual(recolor([[1, 2]], {1: 2, 2: 3}), [[2, 3]])

    def test_swap_colors(self):
        self.assertEqual(swap_colors([[1, 2, 1]], 1, 2), [[2, 1, 2]])

    def test_most_common_color_with_exclude(self):
        self.assertEqual(most_common_color([[0, 0, 5]], exclude=0), 5)

    def test_most_common_color_empty_after_exclude(self):
        with self.assertRaises(ValueError):
            most_common_color([[0, 0]], exclude=0)


class TestFillEnclosed(unittest.TestCase):
    def test_fills_enclosed_interior_only(self):
        grid = [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
        result = fill_enclosed(grid, fill_color=2)
        self.assertEqual(result[2][2], 2)
        self.assertEqual(result[0][0], 0)


class TestRegistry(unittest.TestCase):
    def test_every_registry_transform_returns_a_rectangle(self):
        grids = [[[0]], GRID, [[0, 1, 0], [1, 1, 1], [0, 1, 0]]]
        for name, fn in TRANSFORM_REGISTRY.items():
            for grid in grids:
                with self.subTest(transform=name, grid=grid):
                    result = fn([row[:] for row in grid])
                    self.assertTrue(result)
                    self.assertEqual(len({len(row) for row in result}), 1)


if __name__ == '__main__':
    unittest.main()
