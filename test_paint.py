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

    def test_a_road_has_its_start_its_stop_and_even_steps(self):
        got = paint.road([{0: 1.0}, {1: 0.5, 2: 0.5}], 3)
        self.assertEqual((got[0], got[-1], len(got)), ({0: 1.0}, {1: 0.5, 2: 0.5}, 5))
        self.assertAlmostEqual(got[1][0], 0.75)
        self.assertEqual(paint.road([{0: 1.0}, {0: 1.0}], 9), [{0: 1.0}])

    def test_a_new_road_replaces_the_old_one_and_saves_as_gif_and_mp4(self):
        before = self.app.count
        path = [dict(mix=[[0, 1]]), dict(mix=[[1, 0.5], [2, 0.5]])]
        self.assertTrue(self.app.submit(dict(path=path, between=9))['ok'])      # replaced before it starts
        self.assertTrue(self.app.submit(dict(path=path, between=2))['ok'])
        self.app.work_one(timeout=1)
        self.app.work_one(timeout=1)
        self.assertEqual(self.app.count - before, 4)
        for kind in ('gif', 'mp4'):
            out = self.app.film(dict(kind=kind, road=self.app.road))
            self.assertEqual((out['ok'], out['pictures']), (True, 4), out)

    def test_stop_and_bad_paths(self):
        before = self.app.count
        self.app.submit(dict(path=[dict(mix=[[0, 1]])]))
        self.app.stop()
        self.app.work_one(timeout=1)
        self.assertEqual(self.app.count, before)
        self.assertFalse(self.app.submit(dict(path=[dict(mix=[[10 ** 9, 1]])]))['ok'])


if __name__ == '__main__':
    unittest.main()
