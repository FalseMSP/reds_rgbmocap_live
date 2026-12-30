"""GUI-side handle for the live face worker subprocess."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

from .paths import ROOT


class LiveFaceSession:
    """Owns the live_face worker process; latest state is read on the GUI timer.

    The worker speaks one JSON object per stdout line (mocap/live_face.py).
    Faces are optional: any failure keeps the session stopped with a
    readable message, and body streaming continues unaffected.
    """

    def __init__(self):
        self.process = None
        self.reader = None
        self.lock = threading.Lock()
        self.status = ''
        self.delegate = None
        self.latest = None          # (monotonic seconds, [52 floats]) or None
        self.message = ''

    @property
    def running(self):
        return self.process is not None and self.process.poll() is None

    def start(self, device, delegate='auto', neutral=False):
        if self.running:
            return True
        from .paths import worker_command
        arguments = ['--device', str(device), '--delegate', delegate]
        if neutral:
            arguments.append('--neutral')
        try:
            command = worker_command('live_face', *arguments)
        except RuntimeError as error:
            self.message = str(error)
            return False
        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['PYTHONUNBUFFERED'] = '1'
        try:
            self.process = subprocess.Popen(
                command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding='utf8', errors='replace', bufsize=1,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except OSError as error:
            self.message = f'Cannot start the face worker: {error}'
            self.process = None
            return False
        with self.lock:
            self.latest = None
            self.delegate = None
            self.status = 'starting'
            self.message = ''
        self.reader = threading.Thread(target=self._read, daemon=True,
                                       name='live-face-reader')
        self.reader.start()
        return True

    def _read(self):
        try:
            for line in self.process.stdout:
                line = line.strip()
                if not line or not line.startswith('{'):
                    continue
                try:
                    packet = json.loads(line)
                except ValueError:
                    continue
                kind = packet.get('type')
                with self.lock:
                    if kind == 'face':
                        if packet.get('valid'):
                            self.latest = (time.monotonic(),
                                           [float(v) for v in packet.get('values', ())])
                        else:
                            self.latest = None
                        self.status = ''
                    elif kind == 'status':
                        self.delegate = packet.get('delegate')
                        self.status = packet.get('message', '')
                    elif kind == 'error':
                        self.status = ''
                        self.message = packet.get('message', 'Face worker failed.')
        except (OSError, ValueError):
            pass
        finally:
            try:
                self.process.stdout.close()
            except OSError:
                pass
            with self.lock:
                if not self.message:
                    self.message = 'Face worker stopped.'
                self.latest = None

    def face(self, max_age=0.5):
        """(channels_ok, values) — fresh blendshape values or None."""
        with self.lock:
            if self.latest is None:
                return None
            stamp, values = self.latest
        if time.monotonic() - stamp > max_age:
            return None
        return values

    def stop(self):
        process, self.process = self.process, None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                    process.wait(timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        with self.lock:
            self.latest = None
            self.status = ''
