"""python3.13 -m unittest -v test_paint. Tiny random models: checks the wiring, not the pictures."""
import tempfile
import unittest

import paint
import tiny


class Sliding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.app = paint.Studio(tiny.lens(), size=128, runs=cls.dir.name, words='wordnet', limit=200)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_in_betweens_are_evenly_spaced_and_end_where_you_let_go(self):
        got = paint.along([({0: 1.0}, 0.0), ({1: 1.0}, 10.0), ({2: 1.0}, 40.0)], 4)
        self.assertEqual(got[0], {1: 1.0})
        self.assertAlmostEqual(got[1][2], 1 / 3)
        self.assertEqual(got[-1], {2: 1.0})

    def test_a_path_paints_one_picture_more_than_the_images_between(self):
        before = self.app.count
        path = [dict(mix=[[0, 1]], d=0), dict(mix=[[1, 0.5], [2, 0.5]], d=5)]
        self.assertTrue(self.app.submit(dict(path=path, between=3))['ok'])
        self.app.work_one(timeout=1)
        self.assertEqual(self.app.count - before, 4)
        self.assertEqual(len(self.app.new_frames(before - 1)['items']), 4)

    def test_stop_and_bad_paths(self):
        before = self.app.count
        self.app.submit(dict(path=[dict(mix=[[0, 1]], d=0)]))
        self.app.stop()
        self.app.work_one(timeout=1)
        self.assertEqual(self.app.count, before)
        self.assertFalse(self.app.submit(dict(path=[dict(mix=[[10 ** 9, 1]], d=0)]))['ok'])


if __name__ == '__main__':
    unittest.main()
