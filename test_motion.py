import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from demo import generate
from motion import MotionDetector, run


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.detector = MotionDetector()
        self.frame = np.zeros((160, 240, 3), np.uint8)

    def test_static(self):
        for _ in range(10):
            self.assertEqual(self.detector.detect(self.frame), [])

    def test_location(self):
        self.detector.detect(self.frame)
        self.frame[40:100, 80:140] = 240
        (x, y, w, h), = self.detector.detect(self.frame)
        self.assertTrue(x <= 80 and y <= 40 and x + w >= 140 and y + h >= 100)
        self.assertLess(w * h, 90 * 90)

    def test_small_change(self):
        self.detector.detect(self.frame)
        self.frame[40:45, 50:55] = 255
        self.assertEqual(self.detector.detect(self.frame), [])

    def test_parameters(self):
        for area, threshold in [(0, 25), (10, 0), (10, 256)]:
            with self.assertRaises(ValueError):
                MotionDetector(area, threshold)

    def test_video_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "input.avi"
            out = Path(folder) / "result.avi"
            generate(src)
            self.assertEqual(run(str(src), self.detector, out, False), (120, 80))
            capture = cv2.VideoCapture(str(out))
            try:
                for i in range(120):
                    ok, frame = capture.read()
                    self.assertTrue(ok)
                    green = cv2.inRange(frame, (0, 145, 0), (135, 255, 145))
                    self.assertEqual(cv2.countNonZero(green) > 30, 20 <= i < 100, i)
            finally:
                capture.release()
            with self.assertRaises(FileExistsError):
                run(str(src), self.detector, out, False)


if __name__ == "__main__":
    unittest.main()
