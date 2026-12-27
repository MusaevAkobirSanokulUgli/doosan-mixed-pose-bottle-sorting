"""Offline regression tests. The fixture is a captured, synchronized Isaac RGB-D pair."""

import unittest
from geometry import batch, grip, ik, fk, pick_R, PLACE_R, MASTER, SLOTS, TCP, project
from plc import Belt
from replay import frame, replay
from vision import ROOT, register, detect, np

DIR = ROOT / "results/seed_42"


class Layout(unittest.TestCase):
    def test_reproducibility(self):
        self.assertEqual(list(batch(42)), list(batch(42)))
        self.assertNotEqual(list(batch(42)), list(batch(43)))

    def test_coverage(self):
        for seed in range(100):
            angles = np.array([a for _, a in batch(seed)])
            self.assertEqual(
                len(set(np.floor((np.rad2deg(angles) + 18) % 360 / 36))), 10
            )

    def test_spawn_bounds_and_separation(self):
        for seed in range(250):
            last = 0.43
            for (x, y, z), a in batch(seed):
                if z > 0.07:
                    self.assertTrue(x - 0.033 > last and x + 0.033 < 5)
                    self.assertTrue(-0.125 < y - 0.033 and y + 0.033 < 0.185)
                    last = x + 0.033
                    continue
                xy = np.array([x, y])
                direction = np.array([np.cos(a), np.sin(a)])
                lateral = np.abs(direction[::-1])
                for start, stop, r in [
                    (-0.095, 0.095, 0.033),
                    (0.0945, 0.1055, 0.0275),
                    (0.1045, 0.1215, 0.0165),
                    (0.121, 0.135, 0.0185),
                ]:
                    for t in [start, stop]:
                        lo = xy + t * direction - r * lateral
                        hi = xy + t * direction + r * lateral
                        self.assertTrue(
                            lo[0] > last
                            and hi[0] < 5
                            and lo[1] > -0.125
                            and hi[1] < 0.185
                        )
                last = x + 0.14

    def test_mixed_layout(self):
        sequences = set()
        for seed in range(250):
            sequence = tuple(p[2] > 0.07 for p, _ in batch(seed))
            self.assertEqual(sum(sequence), 5)
            sequences.add(sequence)
        self.assertGreater(len(sequences), 20)

    def test_upright_path(self):
        for x in [0.78, 0.84]:
            for y in [-0.052, 0.112]:
                q = [0, 0.4, 1.8, 3, 1, -1]
                for dx, z in [
                    (-0.09, 0.365),
                    (-0.09, 0.094),
                    (0, 0.094),
                    (0, 0.126),
                    (0, 0.407),
                ]:
                    target = grip([x + dx, y, z], PLACE_R)
                    q = ik(target, q)
                    np.testing.assert_allclose(fk(q), target, atol=0.0001)

    def test_slots(self):
        self.assertEqual(len(SLOTS), 10)
        self.assertEqual(len(set(SLOTS[:, 0])), 5)
        self.assertEqual(len(set(SLOTS[:, 1])), 2)
        for i, p in enumerate(SLOTS):
            self.assertTrue(
                np.all(abs(p - [0.78, -0.32]) + [0.033, 0.033] < [0.24, 0.16])
            )
            for other in SLOTS[:i]:
                self.assertGreater(np.linalg.norm(p - other), 0.09)

    def test_gripper_orientation(self):
        for a in np.linspace(-np.pi, np.pi, 25):
            R = pick_R(a)
            np.testing.assert_allclose(R[:, 1], [np.cos(a), np.sin(a), 0], atol=1e-9)
            np.testing.assert_allclose(R[:, 2], [0, 0, -1], atol=1e-9)
        np.testing.assert_allclose(PLACE_R[:, 1], [0, 0, 1])

    def test_ik(self):
        q = ik(MASTER, [0, 0.12, 1.32, 3.14, -1.7, 0])
        for i, (p, a) in enumerate(batch(42)):
            for xyz, R, seed in [
                ([0.8, p[1], 0.032], pick_R(a), q),
                ([*SLOTS[i], 0.096], PLACE_R, [0, 0.4, 1.8, 3, 1, -1]),
            ]:
                actual = fk(ik(grip(xyz, R), seed))
                np.testing.assert_allclose(
                    project(actual, [0, 0, TCP]), xyz, atol=0.0001
                )
                np.testing.assert_allclose(actual[:3, :3], R, atol=0.0001)


class Interlocks(unittest.TestCase):
    def setUp(self):
        self.b = Belt()
        self.b.stop(0)

    def test_single_request(self):
        self.b.stop(0.1)
        self.assertEqual(self.b.writes, 1)

    def test_ack_not_zero(self):
        self.assertFalse(self.b.sample(0.5, True, 140))
        self.assertFalse(self.b.sample(0.8, True, 0))
        self.assertFalse(self.b.sample(1.0, True, 0))
        self.assertTrue(self.b.sample(1.2, True, 0))

    def test_no_ack(self):
        with self.assertRaises(ValueError):
            self.b.sample(1.6, False, 0)

    def test_restart(self):
        self.b.sample(0.1, True, 0)
        with self.assertRaises(ValueError):
            self.b.sample(0.2, True, 2)

    def test_stale_ack(self):
        self.b.sample(0.1, True, 20)
        with self.assertRaises(ValueError):
            self.b.sample(0.2, False, 0)

    def test_drive_fault(self):
        with self.assertRaises(ValueError):
            self.b.sample(0.1, True, 0, False)

    def test_no_auto_resume(self):
        self.b.sample(0.1, True, 0)
        self.b.sample(0.5, True, 0)
        with self.assertRaises(ValueError):
            self.b.finish(False, True)
        with self.assertRaises(ValueError):
            self.b.finish(True, False)


class Camera(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = register(*frame(DIR, "board"))
        cls.rgb, cls.depth = frame(DIR, "pick_01")

    def test_inverse(self):
        np.testing.assert_allclose(self.c.R.T @ self.c.R, np.eye(3), atol=1e-6)
        self.assertLess(self.c.audit["max_3d_mm"], 1.5)

    def test_found(self):
        hit = detect(self.c, self.rgb, self.depth)
        self.assertLess(abs(hit["yaw_deg"] - 187.8342), 1.5)

    def test_side_grasp(self):
        hit = detect(self.c, *frame(DIR, "pick_02"))
        self.assertEqual(hit["pose"], "upright")
        self.assertIsNone(hit["yaw_deg"])
        self.assertLess(abs(hit["cap_z_mm"] - 229), 2.5)
        self.assertEqual(hit["z_mm"], 94)

    def test_upright_missing_cap(self):
        rgb, d = frame(DIR, "pick_02")
        r, g, b = rgb.astype(int).transpose(2, 0, 1)
        rgb[(b - r > 40) & (b - g > 13) & (r < 160)] = 128
        self.assertIsNone(detect(self.c, rgb, d))

    def test_wrong_cap_height(self):
        # The colour stays identical. Lower the apparent cap by 20 mm.
        rgb, d = frame(DIR, "pick_02")
        r, g, b = rgb.astype(int).transpose(2, 0, 1)
        d[(b - r > 40) & (b - g > 13) & (r < 160)] += 0.020
        self.assertIsNone(detect(self.c, rgb, d))

    def test_frame_order_independence(self):
        # Revisit a standing case between repeated fallen samples.
        for slot, expected in [
            (2, "upright"),
            (1, "fallen"),
            (1, "fallen"),
            (2, "upright"),
        ]:
            hit = detect(self.c, *frame(DIR, f"pick_{slot:02}"))
            self.assertEqual(hit["pose"], expected)

    def test_zero_depth_on_standing(self):
        rgb, d = frame(DIR, "pick_02")
        self.assertIsNone(detect(self.c, rgb, np.zeros_like(d)))

    def test_isolated_blue_disc(self):
        rgb, d = frame(DIR, "pick_02")
        r, g, b = rgb.astype(int).transpose(2, 0, 1)
        rgb[(r > g + 35) & (r > b + 35) & (r > 105)] = 128
        self.assertIsNone(detect(self.c, rgb, d))

    def test_missing_mark(self):
        clone = self.rgb.copy()
        u, v = np.rint(self.c.marks[0]).astype(int)
        clone[v - 20 : v + 20, u - 20 : u + 20] = 0
        with self.assertRaises(ValueError):
            detect(self.c, clone, self.depth)

    def test_cap_missing(self):
        clone = self.rgb.copy()
        r, g, b = clone.astype(int).transpose(2, 0, 1)
        clone[(b - r > 40) & (b - g > 13) & (r < 160)] = 128
        self.assertIsNone(detect(self.c, clone, self.depth))

    def test_no_depth(self):
        self.assertIsNone(detect(self.c, self.rgb, np.zeros_like(self.depth)))

    def test_profile_change(self):
        with self.assertRaises(ValueError):
            detect(self.c, self.rgb[:-1], self.depth)

    def test_depth_shape(self):
        with self.assertRaises(ValueError):
            detect(self.c, self.rgb, self.depth[:-1])

    def test_full_batch(self):
        self.assertEqual(replay(DIR)["verified"], 10)


class SecondBatch(unittest.TestCase):
    def test_second_mixed_seed(self):
        report = replay(ROOT / "results/seed_73")
        self.assertEqual(report["seed"], 73)
        self.assertEqual(report["verified"], 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
