import unittest

from solver.rules.color_solver import (
    build_geometric_plus_color,
    build_multi_recolor_transforms,
    infer_color_mapping,
)
from solver.rules.transformations import TRANSFORM_REGISTRY


class TestInferColorMapping(unittest.TestCase):
    def test_consistent_mapping(self):
        self.assertEqual(infer_color_mapping([[1, 2]], [[3, 4]]), {1: 3, 2: 4})

    def test_inconsistent_mapping_returns_none(self):
        self.assertIsNone(infer_color_mapping([[1, 1]], [[3, 4]]))

    def test_shape_mismatch_returns_none(self):
        self.assertIsNone(infer_color_mapping([[1]], [[1, 2]]))


class TestBuildMultiRecolor(unittest.TestCase):
    def test_subset_colors_in_second_pair_still_consistent(self):
        # Pair 2 only shows color 1; it must not reject the mapping
        # learned from pair 1 just because the dicts differ.
        pairs = [
            {'input': [[1, 2]], 'output': [[3, 4]]},
            {'input': [[1, 1]], 'output': [[3, 3]]},
        ]
        transforms = build_multi_recolor_transforms(pairs)
        self.assertEqual(len(transforms), 1)
        fn = next(iter(transforms.values()))
        self.assertEqual(fn([[2, 1]]), [[4, 3]])

    def test_conflicting_pairs_build_nothing(self):
        pairs = [
            {'input': [[1]], 'output': [[3]]},
            {'input': [[1]], 'output': [[4]]},
        ]
        self.assertEqual(build_multi_recolor_transforms(pairs), {})

    def test_identity_and_empty_build_nothing(self):
        self.assertEqual(build_multi_recolor_transforms([]), {})
        pairs = [{'input': [[1]], 'output': [[1]]}]
        self.assertEqual(build_multi_recolor_transforms(pairs), {})


class TestGeometricPlusColor(unittest.TestCase):
    def test_rotate_plus_recolor_is_learned(self):
        # Output is rotate_270 (clockwise) with 1 recolored to 5.
        pairs = [
            {'input': [[1, 2], [3, 4]], 'output': [[3, 5], [4, 2]]},
            {'input': [[1, 0], [0, 2]], 'output': [[0, 5], [2, 0]]},
        ]
        transforms = build_geometric_plus_color(pairs, TRANSFORM_REGISTRY)
        matches = [fn for fn in transforms.values()
                   if fn([[1, 2], [3, 4]]) == [[3, 5], [4, 2]]]
        self.assertTrue(matches)

    def test_empty_pairs_build_nothing(self):
        self.assertEqual(build_geometric_plus_color([], TRANSFORM_REGISTRY), {})


if __name__ == '__main__':
    unittest.main()
