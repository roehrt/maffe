"""Run against an installed wheel: python tests/test_python.py."""

from importlib.metadata import version
import unittest

import maffe


class PythonBindingsTest(unittest.TestCase):
    first = "((a,b),(c,d));"
    second = "((a,c),(b,d));"

    def assert_partition(self, partition, size):
        self.assertEqual(len(partition), size)
        self.assertTrue(all(partition))
        self.assertEqual(sorted(leaf for block in partition for leaf in block), list("abcd"))

    def test_version(self):
        self.assertEqual(maffe.__version__, version("maffe"))

    def test_rooted_identical(self):
        self.assert_partition(maffe.solve([self.first, self.first]), 1)

    def test_rooted_disagreement(self):
        trees = [self.first, self.second]
        partition = maffe.solve(trees)
        self.assert_partition(partition, 3)
        forest = maffe.induced_forest(trees[0], partition)
        self.assertEqual(len(forest), len(partition))
        self.assertTrue(all(tree.endswith(";") for tree in forest))

    def test_unrooted_identical(self):
        self.assert_partition(maffe.solve([self.first, self.first], rooted=False), 1)

    def test_unrooted_disagreement(self):
        self.assert_partition(maffe.solve([self.first, self.second], rooted=False), 2)
        self.assert_partition(maffe.solve(["(a,b,(c,d));", "(a,c,(b,d));"], rooted=False), 2)

    def test_unrooted_rejects_approximation(self):
        for options in ({"approx_factor": 1.5}, {"approx_offset": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                maffe.solve([self.first, self.second], rooted=False, **options)

    def test_distance(self):
        self.assertEqual(maffe.rspr_dist(self.first, self.first), 0)
        self.assertEqual(maffe.rspr_dist("((a,b),c);", "((a,c),b);"), 1)
        self.assertEqual(maffe.tbr_dist(self.first, self.first), 0)
        self.assertEqual(maffe.tbr_dist(self.first, self.second), 1)

    def test_restriction(self):
        for rooted in (True, False):
            with self.subTest(rooted=rooted):
                self.assertEqual(maffe.induced_subtree(self.first, ["a", "b"], rooted=rooted), "(a,b);")
                self.assertEqual(maffe.induced_subtree(self.first, ["c"], rooted=rooted), "c;")
                self.assertEqual(
                    maffe.induced_forest(self.first, [["a", "b"], ["c", "d"]], rooted=rooted),
                    ["(a,b);", "(c,d);"],
                )
        self.assertEqual(maffe.induced_subtree(self.first, list("abcd")), "((a,b),(c,d));")
        tree = "(a,b,(c,(d,e)));"
        self.assertEqual(maffe.induced_subtree(tree, list("abcde"), rooted=False), tree)
        self.assertEqual(maffe.induced_subtree(tree, list("acd"), rooted=False), "(a,c,d);")
        with self.assertRaises(ValueError):
            maffe.induced_subtree(tree, ["a"])

    def test_deprecated_names(self):
        trees = [self.first, self.second]
        with self.assertWarns(DeprecationWarning):
            self.assert_partition(maffe.solve_unrooted(trees), 2)
        with self.assertWarns(DeprecationWarning):
            self.assertEqual(maffe.restrict_tree(trees, ["a", "b"]), "(a,b);")
        with self.assertWarns(DeprecationWarning):
            self.assertEqual(maffe.restrict_solution(trees, [["a", "b"], ["c"]]), ["(a,b);", "c;"])

    def test_log_levels(self):
        for level in (0, "quiet", maffe.LogLevel.QUIET):
            with self.subTest(level=level):
                self.assert_partition(maffe.solve([self.first, self.first], log_level=level), 1)
        for level, error in ((True, TypeError), (1.5, TypeError), ("invalid", ValueError), (3, ValueError)):
            with self.subTest(level=level), self.assertRaises(error):
                maffe.solve([self.first, self.first], log_level=level)

    def test_invalid_trees(self):
        for trees in ([], ["((a,a),b);"], ["(a,b,c);"], [self.first, "((a,b),(c,e));"]):
            with self.subTest(trees=trees), self.assertRaises(ValueError):
                maffe.solve(trees)
        with self.assertRaises(ValueError):
            maffe.solve([self.first], rooted=False)
        for rooted in (True, False):
            for leaves in ([], ["unknown"]):
                with self.subTest(rooted=rooted, leaves=leaves), self.assertRaises(ValueError):
                    maffe.induced_subtree(self.first, leaves, rooted=rooted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
