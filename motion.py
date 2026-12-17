import argparse
import math
from pathlib import Path

import cv2
import numpy as np


class MotionDetector:
    def __init__(self, min_area=600, threshold=25):
        if min_area < 1 or not 1 <= threshold <= 255:
            raise ValueError("Use a positive area and a threshold from 1 to 255.")
        self.min_area = min_area
        self.threshold = threshold
        self.background = None
        self.kernel = np.ones((5, 5), np.uint8)

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 0)
        if self.background is None or self.background.shape != gray.shape:
            self.background = gray.astype(np.float32)
            return []

        delta = cv2.absdiff(gray, cv2.convertScaleAbs(self.background))
        mask = cv2.compare(delta, self.threshold, cv2.CMP_GE)
        cv2.accumulateWeighted(gray, self.background, 0.01)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= self.min_area]


def run(source, detector, output=None, preview=True):
    if output and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Output already exists: {output}")
    if output and output.suffix.lower() != ".avi":
        raise ValueError("Use an .avi output path.")
    capture = cv2.VideoCapture(source)
    writer = None
    frames = active = 0
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open source: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30
        delay = 1 if isinstance(source, int) else max(1, round(1000 / fps))
        while True:
            ok, frame = capture.read()
            if not ok:
                if not frames or isinstance(source, int):
                    raise OSError("Cannot read frames from the source.")
                break
            boxes = detector.detect(frame)
            frames += 1
            active += bool(boxes)
            for x, y, w, h in boxes:
                cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (50, 210, 90), 2)
            if output:
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
                    if not writer.isOpened():
                        raise OSError(f"Cannot create video: {output}")
                writer.write(frame)
            if preview:
                cv2.imshow("Motion detection", frame)
                if cv2.waitKey(delay) & 0xFF in (27, ord("q")):
                    break
        return frames, active
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Detect motion in a fixed camera view.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", help="Input video path")
    source.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--min-area", type=int, default=600, help="Minimum contour area in pixels")
    parser.add_argument("--threshold", type=int, default=25, help="Minimum intensity change")
    parser.add_argument("--output", type=Path, help="New AVI file for annotated frames")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    try:
        detector = MotionDetector(args.min_area, args.threshold)
        frames, active = run(args.video if args.video is not None else args.camera,
                             detector, args.output, not args.no_preview)
    except (ValueError, OSError, cv2.error) as exc:
        parser.error(str(exc))
    print(f"Frames: {frames} | Motion frames: {active}")


if __name__ == "__main__":
    main()
