"""Live face worker logic and cross-platform plumbing tests (no Qt, no GPU)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from mocap.face_smoothing import expression_profile
from mocap.live_face import (NeutralCalibration, blendshape_vector,
                             select_delegate)
from mocap.pear.temporal_filter import AdaptiveFilter

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------- worker logic

class Category:
    def __init__(self, name, score):
        self.category_name = name
        self.score = score


def test_blendshape_vector_maps_and_fills():
    from mocap.face_data import CHANNELS
    categories = [Category('jawOpen', .5), Category('eyeBlinkLeft', 1.),
                  Category('_neutral', .9), Category('notAChannel', .7)]
    values = blendshape_vector(categories, CHANNELS)
    assert len(values) == len(CHANNELS)
    assert values[CHANNELS.index('jawOpen')] == .5
    assert values[CHANNELS.index('eyeBlinkLeft')] == 1.
    # unknown channels are ignored; missing channels stay zero
    assert values[CHANNELS.index('mouthSmileLeft')] == 0.


def test_neutral_calibration_relative_values():
    neutral = NeutralCalibration(armed=True)
    calm = [0.05] * 52
    for _ in range(40):
        neutral.capture(calm)
    assert neutral.samples == 40
    expressive = list(calm)
    expressive[0] = 0.55  # jawOpen from a 0.05 baseline
    out = neutral.relative(expressive)
    assert out[0] == pytest.approx(0.5 / 0.95, abs=1e-3)
    assert all(0. <= v <= 1. for v in out)


def test_neutral_calibration_passthrough_when_unarmed():
    neutral = NeutralCalibration(armed=False)
    neutral.capture([1.] * 52)
    values = [.3] * 52
    assert neutral.relative(values) is values


class _FakeDelegate:
    CPU = 'CPU'
    GPU = 'GPU'


class _FakeMediapipe:
    """Minimal stand-in matching the pieces build_task() touches."""

    def __init__(self, gpu_works):
        self.gpu_works = gpu_works
        base = self

        class BaseOptions:
            Delegate = _FakeDelegate

            def __init__(self, model_asset_path=None, delegate=None):
                self.delegate = delegate

        class Options:
            def __init__(self, **kwargs):
                self.base_options = kwargs['base_options']

        class Task:
            @staticmethod
            def create_from_options(options):
                if options.base_options.delegate == 'GPU' and not base.gpu_works:
                    raise RuntimeError('no EGL display')
                return object()

        class RunningMode:
            VIDEO = 'VIDEO'
            IMAGE = 'IMAGE'

        class Vision:
            FaceLandmarkerOptions = Options
            FaceLandmarker = Task
        Vision.RunningMode = RunningMode

        class tasks:
            pass
        tasks.BaseOptions = BaseOptions
        self.tasks = tasks
        self.vision = Vision()


def test_select_delegate_falls_back_to_cpu():
    mp = _FakeMediapipe(gpu_works=False)
    # auto: the GPU probe fails -> CPU without raising
    assert select_delegate(mp, mp.vision, 'model.task', 'auto') == 'cpu'
    # explicit gpu: the failure surfaces to the caller
    with pytest.raises(RuntimeError):
        select_delegate(mp, mp.vision, 'model.task', 'gpu')
    # cpu requested: the GPU delegate is never probed
    assert select_delegate(mp, mp.vision, 'model.task', 'cpu') == 'cpu'


def test_select_delegate_uses_gpu_when_available():
    mp = _FakeMediapipe(gpu_works=True)
    assert select_delegate(mp, mp.vision, 'model.task', 'auto') == 'gpu'


def test_face_smoothing_profiles_and_filter():
    # the worker reuses the exporter's per-channel One-Euro tuning
    assert expression_profile('eyeBlinkLeft')[0] > expression_profile('jawOpen')[0]
    assert expression_profile('jawOpen')[0] > expression_profile('cheekPuff')[0]
    from mocap.face_data import CHANNELS
    profiles = np.asarray([expression_profile(name) for name in CHANNELS])
    smoothing = AdaptiveFilter(min_cutoff=profiles[:, 0], beta=profiles[:, 1],
                               max_cutoff=profiles[:, 2])
    # a step input converges; noise at rest is damped
    values = np.full(len(CHANNELS), 0.1, dtype=np.float32)
    out = [smoothing.update(values, 1 / 30.) for _ in range(30)]
    assert abs(float(out[-1][0]) - 0.1) < 1e-5
    jittered = []
    for i in range(60):
        x = values.copy()
        x[0] = 0.1 + (0.01 if i % 2 else -0.01)
        jittered.append(float(smoothing.update(x, 1 / 30.)[0]))
    assert np.std(jittered[20:]) < 0.004


def test_live_face_worker_protocol_lines(capsys):
    """main() with an unusable camera fails cleanly and emits one JSON error line.

    (On hosts without a display stack the import itself fails; either way
    the worker must speak its line protocol, never a bare traceback.)"""
    from mocap import live_face
    code = live_face.main(['--device', '987654', '--delegate', 'cpu'])
    assert code == 1
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith('{')]
    assert lines, 'expected a JSON line'
    packet = json.loads(lines[-1])
    assert packet['type'] == 'error' and packet['message']


# ------------------------------------------------------- runtime registry

def test_interpreter_and_site_packages_linux_layout(tmp_path):
    from mocap.runtime_registry import interpreter, site_packages
    runtime = tmp_path / 'runtime'
    (runtime / 'bin').mkdir(parents=True)
    (runtime / 'bin' / 'python3').write_text('', encoding='utf8')
    assert interpreter(runtime) == runtime / 'bin' / 'python3'
    site = runtime / 'lib' / 'python3.10' / 'site-packages'
    site.mkdir(parents=True)
    assert site_packages(runtime) == site


def test_interpreter_prefers_plain_python3(tmp_path):
    from mocap.runtime_registry import interpreter
    runtime = tmp_path / 'runtime'
    (runtime / 'bin').mkdir(parents=True)
    (runtime / 'bin' / 'python3.10').write_text('', encoding='utf8')
    (runtime / 'bin' / 'python3.12').write_text('', encoding='utf8')
    assert interpreter(runtime) == runtime / 'bin' / 'python3.10'


# ----------------------------------------------------------- session lock

def test_app_lock_blocks_second_process():
    holder = subprocess.Popen(
        [sys.executable, '-c',
         'import sys; sys.path.insert(0, %r); from tools.session_lock import app_lock;'
         'from pathlib import Path; import time;'
         'lock = app_lock(Path(%r)); lock.__enter__(); print("held", flush=True); time.sleep(6)'
         % (str(ROOT), str(ROOT))],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == 'held'
        from tools.session_lock import app_lock
        with pytest.raises(RuntimeError, match='Close RGB MoCap'):
            with app_lock(ROOT):
                pass
    finally:
        holder.kill()
        holder.wait(timeout=5)


def test_app_lock_releases():
    from tools.session_lock import app_lock
    with app_lock(ROOT):
        pass
    with app_lock(ROOT):  # re-acquirable immediately after release
        pass


# ---------------------------------------------------------- linux runtime

def test_linux_runtime_state_writer(tmp_path, monkeypatch):
    import tools.linux_runtime as linux_runtime
    monkeypatch.setattr(linux_runtime, 'ROOT', tmp_path)
    (tmp_path / 'installer').mkdir()
    for name in ('runtime-lock.json', 'git-support-lock.json', 'external-assets.json'):
        (tmp_path / 'installer' / name).write_text('{}', encoding='utf8')
    (tmp_path / 'mocap').mkdir()
    (tmp_path / 'mocap' / 'runtime_registry.py').write_text('# registry', encoding='utf8')
    linux_runtime.write_state()
    state = json.loads((tmp_path / '.setup' / 'git-runtime-state.json').read_text())
    import hashlib
    expected = hashlib.sha256(b'{}').hexdigest()
    assert state['lock_sha256'] == expected
    assert state['support_sha256'] == expected
    assert state['assets_sha256'] == expected
    assert state['registry_sha256'] == hashlib.sha256(b'# registry').hexdigest()
