# RGB MoCap Live

RGB MoCap Live supports real-time motion capture models on Windows and Linux.
Track one performer's body and fingers from webcams or synchronized videos,
combine multiple camera views into a single 52-bone pose, and capture live
face expressions. Preview the skeleton and stream **Person 1** to Blender,
Unreal Live Link, or a VMC receiver such as Warudo.

## Getting started

1. Clone the repository or extract its source ZIP into a short writable path
   on x64 with a compatible NVIDIA GPU and driver.
2. Windows: run `install.cmd`, then `RGBMoCapLive.cmd`.
   Linux: run `./install.sh`, then `./RGBMoCapLive.sh`.
3. Choose a [supported capture model](#supported-capture-models) and follow
   its setup guide. Prepare its files in **Model Manager**.
4. Open a clip or assign a webcam and click **Start Live Tracking**. For
   multiple views, open synchronized clips together or assign distinct webcams.
   **Camera Align** estimates the camera poses and floor.
5. Choose a destination in **Stream** and click **Start Stream** — or start
   everything with one click from inside Blender (see
   [One-click Blender](docs/ONE_CLICK.md)).

## Supported capture models

- [PEAR](docs/models/PEAR.md) supports multi-camera tracking and Foot Lock.
- [InstantHMR](docs/models/INSTANTHMR.md) supports multi-camera tracking and
  requires a separate ONNX Runtime CUDA setup.

## Face tracking

Live face capture runs MediaPipe Face Landmarker as its own worker, GPU
accelerated when the platform delegate initializes and CPU otherwise, with
per-channel One-Euro smoothing and a neutral-expression calibration. Face
expressions stream to Blender shape keys (via the bone stream) and to VMC
receivers as `/VMC/Ext/Blend/Shape`. Enable it in the **Stream** tab; a
second webcam can be dedicated to the face.

## One-click from Blender

The Blender add-on can install, launch and connect to Live with a single
**Start One-Click Live** press: it assigns the camera, starts tracking,
streams the rig into Blender (creating it on connect) and drives face shape
keys. See [the one-click guide](docs/ONE_CLICK.md).

## Linux notes

Linux installs build the same managed runtime layout from the readable pins
in `requirements/` plus the PyTorch cu128 wheel index (Windows keeps its
audited win_amd64 wheel locks). Webcams use V4L2. GEM-X and the Unreal Live
Link sender remain Windows-only; PEAR, InstantHMR, face tracking and the
Blender/VMC streams are supported.

## Guides

| Guide | What it covers |
| --- | --- |
| [Live user guide](docs/USER_GUIDE.md) | Installation, tracking, cameras and troubleshooting |
| [Blender](docs/BLENDER_STREAM.md) | Local receiver add-on |
| [Unreal Live Link](docs/UNREAL_LIVE_LINK.md) | Sender, MetaHuman and UE5 mannequin setup |
| [Warudo and VMC](docs/VMC_STREAM.md) | UDP receiver setup |
| [Development](docs/BUILD.md) and [validation](docs/LIVE_VALIDATION.md) | Code entry points and tested configurations |

Live keeps its installer, models, settings and cache in the Live folder.
Video playback and seeking drive the stream. Pausing holds the current
accepted pose. Losing tracking (or stopping it) also holds the last pose:
the streamed rig keeps its position in Blender instead of disappearing, and
only the face relaxes to neutral.

## License

Authored code and documentation use the [MIT License](LICENSE). Model files
are obtained separately under their providers' terms. See
[third-party notices](THIRD_PARTY_NOTICES.md) and [citations](docs/CITATIONS.md).
