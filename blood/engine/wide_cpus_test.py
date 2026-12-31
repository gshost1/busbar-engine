import unittest

from wide_cpus import spread


class SpreadTest(unittest.TestCase):
    def test_six_ccds(self):
        groups = [list(range(i, i + 8)) for i in range(0, 48, 8)]
        for count in (12, 18, 24, 36, 45):
            with self.subTest(cores=count):
                selected = spread(groups, count)
                self.assertEqual([len(g) for g in selected],
                                 [count // 6 + (i < count % 6) for i in range(6)])
                self.assertEqual(len(set().union(*selected)), count)

    def test_partial_affinity(self):
        groups = [[1], [4, 5, 6], [8, 9]]
        self.assertEqual(spread(groups, 5), [[1], [4, 5], [8, 9]])
        self.assertEqual(spread(groups, 2), [[1], [4]])
        for count in (0, 7):
            with self.assertRaises(ValueError):
                spread(groups, count)


if __name__ == "__main__":
    unittest.main()
