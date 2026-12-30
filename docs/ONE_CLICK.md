# One-click live capture from Blender

Press one button in Blender; the app installs, launches, tracks and streams
back. Works on Windows and Linux.

## Setup (once)

1. Blender 4.5 or later: install
   [the RGB MoCap Bone Stream ZIP](../blender_addon/rgbmocap_bone_stream.zip)
   through **Edit > Preferences > Add-ons > Install from Disk** and enable it.
2. In the add-on preferences set **RGB MoCap Live folder** to the Live
   checkout (the folder containing `launch_live.py`).
3. Pick the webcam indexes: **Body camera** (default 0) and optionally a
   dedicated **Face camera** (-1 uses the body camera).

## The button

In the 3D Viewport sidebar (**N**) open **RGB MoCap** and press
**Start One-Click Live**. It then:

1. Installs the private runtime if it is missing (first run only: Windows
   runs `install.cmd`, Linux runs `install.sh`; several GB download — the
   panel shows the installer log).
2. Launches Live with `--autostart --blender-port 49168 --camera N`, so the
   app assigns the camera, opens the Blender stream and starts the face
   worker immediately, downloads any missing tracking models, then starts
   tracking — all by itself.
3. Keeps retrying the connection until the app's listener is up, then
   creates the **Person 1** rig in the scene automatically.
4. Starts the face worker (MediaPipe Face Landmarker, GPU-accelerated when
   the delegate initializes, CPU otherwise) and drives the chosen face
   object's shape keys.
5. **Auto-start** (checkbox under the button) is saved per scene: a file
   saved with it enabled launches everything about a second after it opens.

Press the button again to stop everything.

## Models (once)

One-click downloads missing downloadable models (`pear_model.pt`,
`yolov8s.pt`, …) by itself and waits for them while the stream and face
worker already connect. It cannot bypass the licensed SMPL-X/FLAME geometry
bundle: for that one file the status shows **downloading models** and the
bundle must be imported once in **Model Manager** (see
[PEAR setup](models/PEAR.md#setup)); tracking starts by itself once the
models validate.

## Notes

- **Rig**: the streaming armature is generated from the app's schema on
  connect — nothing to build manually. The add-on reuses the same armature
  across app restarts (stable rig), so retargets and the follow-rig wiring
  keep working between sessions. **Bake** turns the live take into a
  Blender action.
- **Follow rig**: the add-on can drive *your* character directly. Point the
  panel's **Follow Rig** at your armature and tag its control bones with a
  `rgbmocap_link` custom property naming the stream bone to follow. A bone
  tagged `LeftHand` follows the stream hand's motion — position only
  (its own orientation is kept; right for IK targets that plant on the
  ground). A tag ending in `*` (`LeftHand*`, `Head*`, finger joints)
  follows position AND rotation. In both modes the motion is applied as an
  exact delta from the character's own rest pose, so your character keeps
  its proportions, stance and orientation — rotations turn in place about
  the character bone's own position instead of orbiting the streamed
  skeleton's pivots.
- **Tracking loss**: the rig keeps its last pose instead of disappearing;
  the add-on never hides it (a preference can restore the old behavior).
- **Face on Windows**: the face worker opens its own camera handle. If the
  body capture worker already holds the same device and the driver refuses
  a second open, set a separate **Face camera** (a second webcam) or
  disable face tracking.
- **Ports**: one-click uses the port field in the panel (default 49168) on
  both sides.
- The app window stays available for Camera Align, foot lock and manual
  camera placement while streaming.
