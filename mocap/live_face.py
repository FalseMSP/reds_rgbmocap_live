"""Live face expressions from a webcam: ARKit-52 blendshapes over stdout.

Runs as its own process (live_face_boot.py) inside the base ExMR runtime.
Each line on stdout is one JSON object:

    {"type":"face","t":<seconds>,"values":[52 floats],"valid":true}
    {"type":"face","t":<seconds>,"valid":false}        # no face this frame
    {"type":"status","delegate":"gpu"|"cpu","message":"..."}
    {"type":"error","message":"..."}

Blendshapes come from MediaPipe Face Landmarker, GPU-accelerated when the
platform delegate initializes (verified with a probe frame) and falling
back to CPU otherwise. Values are neutral-relative and One-Euro smoothed
per channel (AdaptiveFilter + expression_profile), so receivers get the
same causal filtering the offline exporter uses.

The camera is opened independently of the body tracker. On Windows the
second open of the same device can fail while the capture worker holds
it; pass a different --device (a second webcam) in that case.
"""
from __future__ import annotations

import argparse
import json
import sys
import time


def emit(**value):
    value['t'] = time.monotonic()
    sys.stdout.write(json.dumps(value, separators=(',', ':')) + '\n')
    sys.stdout.flush()


def parse_args(argv):
    parser = argparse.ArgumentParser(prog='live_face')
    parser.add_argument('--device', default='0',
                        help='webcam index (or /dev/videoN path) for the face camera')
    parser.add_argument('--delegate', choices=('auto', 'gpu', 'cpu'), default='auto',
                        help='MediaPipe inference delegate; auto probes GPU once and falls back to CPU')
    parser.add_argument('--width', type=int, default=640, help='capture width request')
    parser.add_argument('--height', type=int, default=480, help='capture height request')
    parser.add_argument('--neutral', action='store_true',
                        help='Start with neutral calibration armed (baseline captured from the first seconds)')
    return parser.parse_args(argv)


def open_camera(cv2, device, width, height):
    cap = cv2.VideoCapture()
    opened = False
    if isinstance(device, str) and device.startswith('/dev/'):
        opened = cap.open(device, cv2.CAP_V4L2) if hasattr(cv2, 'CAP_V4L2') else cap.open(device)
    else:
        index = int(device)
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == 'win32' else []
        backends.append(getattr(cv2, 'CAP_V4L2', -1))
        backends.append(cv2.CAP_ANY)
        for backend in backends:
            if backend == -1:
                continue
            if cap.open(index, backend):
                opened = True
                break
            cap.release()
    if not opened:
        raise RuntimeError('Cannot open the face camera. Close other camera apps, or choose a different Face camera.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError('The face camera opened but delivered no frames.')
    return cap, frame


def build_task(mp, vision, path, delegate):
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=path, delegate=delegate),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True)
    return vision.FaceLandmarker.create_from_options(options)


def select_delegate(mp, vision, path, requested):
    """Probe the GPU delegate with one real graph creation; fall back to CPU.

    The MediaPipe GPU delegate needs working EGL/GL on Linux and is flaky
    on some Windows drivers, so 'auto' trusts only a successful creation.
    """
    if requested == 'cpu':
        return 'cpu'
    try:
        build_task(mp, vision, path, mp.tasks.BaseOptions.Delegate.GPU)
        return 'gpu'
    except Exception:
        if requested == 'gpu':
            raise
        return 'cpu'


def blendshape_vector(categories, channels):
    values = [0.0] * len(channels)
    index = {name: i for i, name in enumerate(channels)}
    for category in categories:
        i = index.get(category.category_name)
        if i is not None:
            values[i] = float(category.score)
    return values


class NeutralCalibration:
    """Live neutral face: EMA baseline while armed, relative values after."""

    def __init__(self, armed):
        self.armed = armed
        self.baseline = None
        self.samples = 0

    def capture(self, values):
        if not self.armed:
            return
        import numpy as np
        x = np.asarray(values, dtype=np.float32)
        if self.baseline is None:
            self.baseline = x.copy()
        else:
            self.baseline = .97 * self.baseline + .03 * x
        self.samples += 1

    def relative(self, values):
        if self.baseline is None or not self.samples:
            return values
        import numpy as np
        x = np.asarray(values, dtype=np.float32)
        # face_neutral.relative_values: cap gain near saturated channels.
        out = np.clip((x - self.baseline) / np.maximum(1. - self.baseline, .1), 0., 1.)
        return out.tolist()

    def disarm(self):
        self.armed = False


def main(argv, emit_line=emit):
    args = parse_args(argv)
    from . import face_runtime
    from .face_data import CHANNELS

    try:
        import cv2
        import numpy as np
        import mediapipe as mp
        from mediapipe.tasks import python as mppython
        from mediapipe.tasks.python import vision

        cache = face_runtime.setup(lambda *a, **k: None)
        model = cache / 'face_landmarker.task'
        if not model.is_file():
            raise RuntimeError('The face landmarker model is missing; rerun setup.')

        delegate = select_delegate(mp, vision, str(model), args.delegate)
        task = build_task(mp, vision, str(model),
                          mp.tasks.BaseOptions.Delegate.GPU if delegate == 'gpu'
                          else mp.tasks.BaseOptions.Delegate.CPU)
        emit_line(type='status', delegate=delegate,
                  message='Face tracking ready on ' + delegate.upper())

        cap, frame = open_camera(cv2, args.device, args.width, args.height)
        neutral = NeutralCalibration(args.neutral)

        # Causal One-Euro smoothing per channel, tuned like the exporter.
        from .pear.temporal_filter import AdaptiveFilter
        from .face_smoothing import expression_profile
        profiles = np.asarray([expression_profile(name) for name in CHANNELS])
        smoothing = AdaptiveFilter(min_cutoff=profiles[:, 0], beta=profiles[:, 1],
                                   max_cutoff=profiles[:, 2])
        previous_t = None
        timestamp_ms = 0
        scout = None  # IMAGE-mode re-detection after a lost track

        while True:
            ok, frame = cap.read()
            if not ok:
                emit_line(type='error', message='The face camera stopped delivering frames.')
                break
            timestamp_ms += 33
            now = time.monotonic()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = None
            try:
                result = task.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
            except Exception:
                result = None
            if not result or not result.face_landmarks or not result.face_blendshapes:
                if scout is None:
                    try:
                        scout = vision.FaceLandmarker.create_from_options(
                            vision.FaceLandmarkerOptions(
                                base_options=mppython.BaseOptions(
                                    model_asset_path=str(model),
                                    delegate=mp.tasks.BaseOptions.Delegate.CPU),
                                running_mode=vision.RunningMode.IMAGE,
                                num_faces=1, output_face_blendshapes=True))
                    except Exception:
                        scout = False
                found = None
                if scout:
                    try:
                        found = scout.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    except Exception:
                        found = None
                if found and found.face_landmarks and found.face_blendshapes:
                    result = found  # reacquired; the VIDEO task re-locks next frame
                else:
                    previous_t = None
                    emit_line(type='face', valid=False)
                    time.sleep(.01)
                    continue
            raw = blendshape_vector(result.face_blendshapes[0], CHANNELS)
            if 'tongueOut' in CHANNELS:
                raw[CHANNELS.index('tongueOut')] = 0.0
            neutral.capture(raw)
            values = neutral.relative(raw)
            dt = 0.0 if previous_t is None else max(0.0, now - previous_t)
            previous_t = now
            smoothed = smoothing.update(np.asarray(values, dtype=np.float32), dt) \
                if dt > 0 else np.asarray(values, dtype=np.float32)
            emit_line(type='face', valid=True, values=[round(float(v), 4) for v in smoothed])
    except KeyboardInterrupt:
        pass
    except Exception as error:
        emit_line(type='error', message=str(error))
        return 1
    return 0
