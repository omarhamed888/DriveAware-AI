import unittest

from src.dataset_loader import make_leakage_free_mrl_splits, make_yawn_splits


class SplitTests(unittest.TestCase):
    def test_small_subject_pool(self):
        records = [(f"s{i:04}_{j}.png", j, f"s{i:04}", "train") for i in range(4) for j in (0, 1)]
        parts = make_leakage_free_mrl_splits(records)
        self.assertEqual(sum(len(s[0]) for s in parts.values()), 8)
        groups = [set(s[2]) for s in parts.values()]
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        self.assertTrue(all(groups))

    def test_unknown_ids_cannot_claim_separation(self):
        with self.assertRaises(ValueError):
            make_leakage_free_mrl_splits([(f"img{i}.jpg", i % 2, f"img{i}", "train") for i in range(10)])

    def test_yawn_test_folder_stays_separate(self):
        records = [(str(i), i % 2, "test" if i < 8 else "train") for i in range(50)]
        parts = make_yawn_splits(records)
        self.assertEqual(set(parts["test"][0]), {str(i) for i in range(8)})
        for split in ("train", "val"):
            self.assertTrue(set(parts["test"][0]).isdisjoint(parts[split][0]))
