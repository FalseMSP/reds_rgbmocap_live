# Stream to Blender

## One click (recommended)

1. In Blender 4.5 or later, install
   [the RGB MoCap Bone Stream ZIP](../blender_addon/rgbmocap_bone_stream.zip)
   through **Edit > Preferences > Add-ons > Install from Disk**, then enable it.
2. In the add-on preferences, set **RGB MoCap Live folder** to this checkout.
3. In the 3D Viewport sidebar, open **RGB MoCap** and press
   **Start One-Click Live**.

The first press installs the runtime if it is missing, launches Live with
`--autostart` (it assigns the camera, starts tracking when the models are
ready, and opens the stream), and connects Blender automatically. The
**Person 1** rig is created on connect. Stop with the same button. Details:
[the one-click guide](ONE_CLICK.md).

## Manual

1. In Live, select **Blender** in the **Stream** tab and click **Start Stream**.
   Use port `49168` on `127.0.0.1` unless you update the port on both sides.
2. In the Blender 3D Viewport sidebar, open **RGB MoCap** and connect.
   Start Live tracking to receive the **Person 1** body and finger rig.

A paused video holds the current pose. Losing tracking holds the last pose too —
the rig stays visible in Blender instead of vanishing; only the face relaxes to
neutral.

## Driving your own character (follow rig)

Instead of animating the generated **Person 1** rig, the add-on can drive
your own armature directly:

1. In the panel, set **Follow Rig** to your character's armature.
2. Tag your control bones with a `rgbmocap_link` custom property (bone
   properties > Custom Properties) whose value is the stream bone to follow
   — for example the neck IK-target bone tagged `Head`, or foot IK targets
   tagged `LeftFoot` / `RightFoot`.
3. Connect. The add-on reads the tags and drives the bones directly each
   frame (no constraints are created on your rig; the tags are the entire
   setup and are re-read on every reconnect, so per-person skeleton changes
   are handled automatically).

Both tag modes replay the streamed person's motion as an exact **delta from
the character's own rest pose**: the character keeps its proportions, stance
and orientation. A plain tag (`LeftFoot`) moves the bone's position and
leaves its orientation alone — right for IK targets that plant on the
ground (feet). A tag ending in `*` (`Head*`, `Hips*`, `LeftHand*`, finger
joints) also replays rotation, applied about the character bone's own
position, so heads turn in place and fingers curl joint by joint instead of
orbiting the streamed skeleton's pivots. The stream rig is sticky: it is
reused across app restarts — the follow wiring and any retargets survive.

While connected, the add-on re-asserts the retarget every tick, so timeline
scrubs or the character's own animation cannot knock it out; stopping the
stream releases the character back to its own animation.

## Face expressions

With **Track face expressions** enabled in Live's **Stream** tab, ARKit-52
blendshapes ride the same stream. In Blender, pick a **Face Object**: a mesh
whose shape keys are named after the ARKit channels (exact, case-insensitive
or underscore-insensitive matches all work). The panel shows how many shapes
are being driven.

