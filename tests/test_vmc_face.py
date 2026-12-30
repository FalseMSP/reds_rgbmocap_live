"""VMC blendshape message format tests (pure bytes, no sockets)."""
import struct

from mocap.vmc_stream import VmcStream


def make_stream():
    """A VmcStream without touching __init__'s validation or sockets."""
    stream = VmcStream.__new__(VmcStream)
    stream.face = None
    return stream


def parse_osc(message):
    """Parse one OSC message: (address, [args]) — addresses are ASCII,
    args here are one string tag and one float."""
    def read_string(data, offset):
        end = data.index(b'\x00', offset)
        text = data[offset:end].decode('ascii')
        return text, end + 1 + ((4 - (end + 1 - offset) % 4) % 4)

    address, offset = read_string(message, 0)
    tags, offset = read_string(message, offset)
    assert tags.startswith(',')
    args = []
    for tag in tags[1:]:
        if tag == 's':
            value, offset = read_string(message, offset)
            args.append(value)
        elif tag == 'f':
            args.append(struct.unpack_from('>f', message, offset)[0])
            offset += 4
        else:
            raise AssertionError('unexpected tag ' + tag)
    assert offset == len(message), 'trailing bytes in OSC message'
    return address, args


def test_blendshape_messages_follow_vmc_format():
    stream = make_stream()
    stream.face = [('jawOpen', 0.5), ('eyeBlinkLeft', 1.0)]
    messages = stream._blend_messages()
    assert len(messages) == 2
    address, args = parse_osc(messages[0])
    assert address == '/VMC/Ext/Blend/Shape'
    assert args == ['jawOpen', 0.5]
    address, args = parse_osc(messages[1])
    assert args == ['eyeBlinkLeft', 1.0]


def test_blendshape_values_clamped_and_cached():
    stream = make_stream()
    stream.face = [('jawOpen', 2.0), ('mouthSmileLeft', -1.0)]
    first = stream._blend_messages()
    address, args = parse_osc(first[0])
    assert args == ['jawOpen', 1.0]          # clamped into [0, 1]
    address, args = parse_osc(first[1])
    assert args == ['mouthSmileLeft', 0.0]
    # the second call reuses the per-channel prefix cache
    assert stream._blend_messages() == first


def test_no_face_sends_no_blend_messages():
    stream = make_stream()
    stream.face = None
    assert stream._blend_messages() == ()
    stream.face = []
    assert stream._blend_messages() == ()
