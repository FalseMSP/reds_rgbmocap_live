"""End-to-end wire tests: BoneStream face packets through a real TCP connection.

The Blender add-on module is loaded with a stubbed bpy (it only needs
Blender for rig/armature work, which these tests avoid); the sender side
(mocap.bone_stream) runs unmodified.
"""
import importlib.util
import socket
import struct
import sys
import threading
import time
import types

import pytest

from mocap.bone_stream import BoneStream


# --------------------------------------------------------------- bpy stub

def _load_addon():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'blender_addon', 'rgbmocap_bone_stream.py')
    fake_bpy = types.ModuleType('bpy')
    props = types.ModuleType('bpy.props')

    def factory(*args, **kwargs):
        return None
    for name in ('StringProperty', 'IntProperty', 'BoolProperty',
                 'FloatProperty', 'PointerProperty', 'EnumProperty'):
        setattr(props, name, factory)
    fake_bpy.props = props
    fake_bpy.types = types.SimpleNamespace(
        Object=type('Object', (), {}),
        Mesh=type('Mesh', (), {}),
        Operator=type('Operator', (), {}),
        Panel=type('Panel', (), {}),
        AddonPreferences=type('AddonPreferences', (), {}),
        Scene=type('Scene', (), {}),
        WindowManager=type('WindowManager', (), {}))
    handlers = types.ModuleType('bpy.app.handlers')
    handlers.persistent = lambda f: f
    app = types.ModuleType('bpy.app')
    app.handlers = handlers
    app.timers = types.SimpleNamespace(register=lambda *a, **k: None,
                                       unregister=lambda *a, **k: None,
                                       is_registered=lambda f: False)
    fake_bpy.app = app
    fake_bpy.utils = types.SimpleNamespace(register_class=lambda c: None,
                                           unregister_class=lambda c: None)
    fake_bpy.path = types.SimpleNamespace(abspath=lambda p: p)
    fake_bpy.context = types.SimpleNamespace()
    fake_bpy.ops = types.SimpleNamespace()
    fake_mathutils = types.ModuleType('mathutils')
    fake_mathutils.Matrix = lambda rows: rows
    sys.modules['bpy'] = fake_bpy
    sys.modules['bpy.props'] = props
    sys.modules['bpy.app'] = app
    sys.modules['bpy.app.handlers'] = handlers
    sys.modules['mathutils'] = fake_mathutils
    try:
        spec = importlib.util.spec_from_file_location('addon_under_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name in ('bpy', 'bpy.props', 'bpy.app', 'bpy.app.handlers',
                     'mathutils'):
            sys.modules.pop(name, None)
    return module


import os  # noqa: E402  (kept close to the stub that uses it)


ACTOR = 'a' * 64
CHANNELS = ['jawOpen', 'eyeBlinkLeft', 'mouthSmileLeft']


class FakeShapeKey:
    def __init__(self, name):
        self.name = name
        self.value = 0.0


class FakeShapeKeys:
    def __init__(self, names):
        self.key_blocks = [FakeShapeKey(n) for n in names]


class FakeData:
    def __init__(self, names):
        self.shape_keys = FakeShapeKeys(names)


class FakeObject:
    def __init__(self, names):
        self.type = 'MESH'
        self.name = 'FaceMesh'
        self.data = FakeData(names)


class FakeCollection:
    children = []


class FakeScene:
    session_uid = 1

    def __init__(self, face_object):
        self.rgbmocap_face_object = face_object
        self.collection = FakeCollection()
        self.objects = []


class FakeViewLayer:
    name = 'ViewLayer'


class FakeContext:
    mode = 'OBJECT'

    def __init__(self, face_object):
        self.scene = FakeScene(face_object)
        self.view_layer = FakeViewLayer()


def _packets(sock):
    """Read length-prefixed packets until quiet."""
    out = []
    sock.settimeout(0.3)
    buffer = bytearray()
    while True:
        try:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buffer.extend(chunk)
        except socket.timeout:
            break
        while len(buffer) >= 5:
            size, = struct.unpack_from('<I', buffer)
            if len(buffer) < size + 4:
                break
            out.append((bytes(buffer[4:5]), bytes(buffer[5:size + 4])))
            del buffer[:size + 4]
    return out


def test_bone_stream_face_roundtrip():
    stream = BoneStream(port=0)  # ephemeral port
    try:
        client = socket.create_connection(('127.0.0.1', stream.port), timeout=2)
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        time.sleep(.1)
        stream.publish((), ())
        stream.publish_face(ACTOR, CHANNELS, [0.5, 1.0, 0.25])
        time.sleep(.3)
        packets = _packets(client)
        kinds = [kind for kind, _ in packets]
        assert b'S' in kinds                      # empty pose snapshot
        assert kinds.count(b'C') == 1              # one channel declaration
        assert kinds.count(b'E') == 1              # one values frame
        header = next(payload for kind, payload in packets if kind == b'C')
        import json
        schema = json.loads(header)
        assert schema['actor'] == ACTOR and schema['channels'] == CHANNELS
        values = next(payload for kind, payload in packets if kind == b'E')
        assert values[:32].hex() == ACTOR
        count, = struct.unpack_from('<H', values, 32)
        assert count == 3
        floats = struct.unpack_from('<3f', values, 34)
        assert floats == pytest.approx((0.5, 1.0, 0.25))
        client.close()
    finally:
        stream.close()


def test_bone_stream_face_clear_frame():
    stream = BoneStream(port=0)
    try:
        client = socket.create_connection(('127.0.0.1', stream.port), timeout=2)
        time.sleep(.1)
        stream.publish_face(ACTOR, CHANNELS, [0.5, 0.5, 0.5])
        stream.publish_face(ACTOR, CHANNELS, None)   # face lost
        time.sleep(.3)
        packets = _packets(client)
        clear = [payload for kind, payload in packets if kind == b'E'][-1]
        count, = struct.unpack_from('<H', clear, 32)
        assert count == 0 and len(clear) == 34
        client.close()
    finally:
        stream.close()


def test_blender_receiver_parses_face():
    addon = _load_addon()
    stream = BoneStream(port=0)
    face_object = FakeObject(['jawOpen', 'eyeBlinkLeft', 'Mouth_Smile_Left'])
    context = FakeContext(face_object)
    addon.receiver = addon.Receiver()
    try:
        addon.receiver.connect(stream.port, context)
        stream.publish((), ())
        stream.publish_face(ACTOR, CHANNELS, [0.5, 1.0, 0.25])
        deadline = time.time() + 3
        while time.time() < deadline and not addon.receiver.face_values:
            addon.receiver.tick(context)
            time.sleep(.02)
        assert addon.receiver.face_values[ACTOR] == pytest.approx((0.5, 1.0, 0.25))
        assert addon.receiver.face_channels[ACTOR] == CHANNELS
        # shape keys driven: exact names plus the case/underscore fallback
        addon.receiver.tick(context)
        blocks = {k.name: k for k in face_object.data.shape_keys.key_blocks}
        assert blocks['jawOpen'].value == pytest.approx(0.5)
        assert blocks['eyeBlinkLeft'].value == pytest.approx(1.0)
        assert blocks['Mouth_Smile_Left'].value == pytest.approx(0.25)
        assert 'Face: 3/3' in addon.receiver.face_status
        addon.receiver.close()
    finally:
        stream.close()


def test_blender_receiver_reports_missing_shape_keys():
    addon = _load_addon()
    stream = BoneStream(port=0)
    context = FakeContext(FakeObject(['unrelated']))
    addon.receiver = addon.Receiver()
    try:
        addon.receiver.connect(stream.port, context)
        stream.publish((), ())
        stream.publish_face(ACTOR, CHANNELS, [0.5, 1.0, 0.25])
        deadline = time.time() + 3
        while time.time() < deadline and not addon.receiver.face_values:
            addon.receiver.tick(context)
            time.sleep(.02)
        addon.receiver.tick(context)
        assert 'no matching shape keys' in addon.receiver.face_status
        addon.receiver.close()
    finally:
        stream.close()


def test_launcher_runtime_detection(tmp_path):
    addon = _load_addon()
    launcher = addon.Launcher()
    assert launcher.runtime_python(str(tmp_path)) is None
    linux = tmp_path / 'runtime' / 'bin'
    linux.mkdir(parents=True)
    (linux / 'python3').write_text('#!/bin/sh\n', encoding='utf8')
    assert launcher.runtime_python(str(tmp_path)).endswith('bin/python3')
    windows = tmp_path / 'runtime' / 'python.exe'
    windows.write_text('', encoding='utf8')
    # the Linux layout wins when both exist (it is checked first)
    assert launcher.runtime_python(str(tmp_path)).endswith('bin/python3')
