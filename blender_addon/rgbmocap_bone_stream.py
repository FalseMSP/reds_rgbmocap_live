"""Standalone RGB MoCap bone stream receiver for Blender."""

bl_info = {
    'name': 'RGB MoCap Bone Stream', 'blender': (4, 5, 0),
    'version': (2, 1, 0), 'category': 'Animation',
}

from hashlib import sha256
from array import array
import collections
import json
import math
import os
import socket
import struct
import subprocess
import threading
import time

import bpy
from bpy.app.handlers import persistent
from mathutils import Matrix, Vector, Quaternion

PORT = 49168
LIMIT = 1024 * 1024
SNAPSHOT = struct.Struct('<QH')
ACTOR_FRAME = struct.Struct('<II')
SELECTION_COUNT = struct.Struct('<H')
FACE_VALUES = struct.Struct('<H')
ACTOR_ID_BYTES = 32
MAX_ACTORS = 128
MAX_BAKE_FRAMES = 36000
COLLECTION = 'RGB MoCap Stream'
OWNER = 'rgbmocap_bone_stream'
SKELETON = 'rgbmocap_stream_skeleton'
ACTOR = 'rgbmocap_stream_actor'
BONE_INDEX = 'rgbmocap_stream_bone_index'
REGISTRY_PREFIX = 'stream_rig_'
LINK = 'rgbmocap_link'


def managed_collection(scene):
    return next((c for c in scene.collection.children if c.get(OWNER)), None)


def registry_key(actor, skeleton):
    return REGISTRY_PREFIX + sha256(f'{actor}/{skeleton}'.encode('utf-8')).hexdigest()[:48]


def tagged_rigs(scene):
    return [obj for obj in scene.objects if obj.type == 'ARMATURE' and obj.get(OWNER)
            and obj.get(ACTOR) and obj.get(SKELETON)]


def canonical_rigs(scene):
    collection = managed_collection(scene)
    by_identity = {}
    for obj in tagged_rigs(scene):
        key = registry_key(obj[ACTOR], obj[SKELETON])
        by_identity.setdefault(key, []).append(obj)
    for key, matches in by_identity.items():
        registered = collection.get(key) if collection is not None else None
        if registered in matches:
            yield registered
        elif len(matches) == 1 and (collection is None or key not in collection):
            yield matches[0]


def forget_rig(scene, obj):
    collection = managed_collection(scene)
    if collection is not None:
        key = registry_key(obj[ACTOR], obj[SKELETON])
        if collection.get(key) == obj:
            collection[key] = False


def claim_stale_rig(context, actor, skeleton_key, names, live_objects):
    """Stable-rig mode: reuse a leftover stream armature with the same bone
    topology when the app restarts, so the follow rig keeps pointing at
    the same armature (same object, same bone names). The skeleton hash can
    legitimately change between sessions (re-fitted proportions); stream poses
    are parent-relative, so a claimed rig adopts the new proportions on the
    first frame. Never touches rigs that are streaming right now."""
    def topology_matches(obj):
        indexed = {bone[BONE_INDEX]: bone.name for bone in obj.data.bones
                   if BONE_INDEX in bone}
        return (len(indexed) == len(names)
                and all(indexed.get(i) == name for i, name in enumerate(names)))
    candidates = [obj for obj in tagged_rigs(context.scene)
                  if obj not in live_objects and topology_matches(obj)]
    if not candidates:
        return None
    collection = managed_collection(context.scene)
    obj = next((c for c in candidates if collection is not None
                and collection.get(registry_key(c[ACTOR], c[SKELETON])) == c),
               candidates[0])
    if obj[ACTOR] != actor or obj[SKELETON] != skeleton_key:
        previous, old_key = obj[ACTOR], obj[SKELETON]
        obj[ACTOR] = actor
        obj[SKELETON] = skeleton_key
        if collection is not None:
            for entry in list(collection.keys()):
                if entry.startswith(REGISTRY_PREFIX) and collection.get(entry) == obj:
                    collection[entry] = False
        print(f'RGB MoCap: reusing stream rig {obj.name!r} '
              f'(person {previous[:8]}... -> {actor[:8]}..., new skeleton)')
    return obj


def fit_yaw(source, target):
    """Rotation about the vertical, in radians, that best carries the
    source points' horizontal layout onto the target's - the frame yaw
    between two poses of a skeleton - or None when the layout is too
    degenerate to pin a yaw down."""
    try:
        import numpy
    except ImportError:
        return None
    source = numpy.asarray(source, dtype=numpy.float64)[:, :2]
    target = numpy.asarray(target, dtype=numpy.float64)[:, :2]
    source = source - source.mean(axis=0)
    target = target - target.mean(axis=0)
    cross = float((source[:, 0] * target[:, 1]
                   - source[:, 1] * target[:, 0]).sum())
    dot = float((source[:, 0] * target[:, 0]
                 + source[:, 1] * target[:, 1]).sum())
    if math.hypot(cross, dot) < 1e-9:
        return None
    return math.atan2(cross, dot)


def fit_upright(source, target, yaw):
    """Similarity whose rotation is fixed to the given vertical yaw: the
    uniform scale and translation carrying the source points onto the
    target points (reflections impossible by construction), or None when
    the points are too few or too degenerate."""
    if len(source) < 3:
        return None
    try:
        import numpy
    except ImportError:
        return None
    source = numpy.asarray(source, dtype=numpy.float64)
    target = numpy.asarray(target, dtype=numpy.float64)
    centered = source - source.mean(axis=0)
    spread = target - target.mean(axis=0)
    spans = numpy.linalg.svd(centered, compute_uv=False)
    if (spans.size < 2 or spans[0] < 1e-9 or spans[1] < spans[0] * 1e-6
            or numpy.linalg.norm(spread) < 1e-9):
        return None  # collinear or collapsed: nothing is pinned down
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = numpy.array(((cosine, -sine, 0.0), (sine, cosine, 0.0),
                            (0.0, 0.0, 1.0)))
    rotated = centered @ rotation.T
    scale = float((spread * rotated).sum() / (centered ** 2).sum())
    if not numpy.isfinite(scale) or not 0.25 <= scale <= 4.0:
        return None
    fitted = scale * rotation
    offset = target.mean(axis=0) - fitted @ source.mean(axis=0)
    return Matrix((
        (*(float(v) for v in fitted[0]), float(offset[0])),
        (*(float(v) for v in fitted[1]), float(offset[1])),
        (*(float(v) for v in fitted[2]), float(offset[2])),
        (0.0, 0.0, 0.0, 1.0)))


def detect_follow_rig(context, stream_objects):
    """The character armature to drive when the scene's Follow Rig pointer
    is unset: the armature whose own bones carry rgbmocap_link tags. Stream
    rigs never qualify."""
    best, tagged = None, 0
    for obj in context.scene.objects:
        if (obj.type != 'ARMATURE' or obj.library is not None
                or obj.get(OWNER) or obj in stream_objects):
            continue
        count = sum(1 for bone in obj.data.bones if LINK in bone)
        if count > tagged:
            best, tagged = obj, count
    return best


def stance_bones(stream_rig):
    """Stream bones whose joints pin the skeleton's frame: everything
    except the arm/hand subtrees, whose positions follow the person's
    stance (arms lowered vs the T-pose bind) rather than the frame.
    Yaw, scale and anchor fits use only these."""
    excluded = set()
    for root_name in ('LeftArm', 'RightArm'):
        stack = [stream_rig.pose.bones[root_name].bone] \
            if root_name in stream_rig.pose.bones else []
        while stack:
            bone = stack.pop()
            excluded.add(bone.name)
            stack.extend(bone.children)
    return excluded


class Follower:
    """One-to-one copy of the streamed pose onto a tagged character rig.

    Tag bones of the character with a 'rgbmocap_link' custom property whose
    value names the stream bone to copy (a trailing '*' is ignored). Every
    tagged bone then copies its streamed bone exactly, through the
    placement fitted when the stream connects:

        character bone pose  ==  place @ streamed bone pose

    Joint for joint and axis for axis: wherever the person's joint is,
    the character's joint is; wherever the person's bone points, the
    character's bone points. For a character rig that matches the stream
    skeleton (same bones, same names) the per-chain carries are identity
    and this is a literal copy of the streamed bases on a placed root.

    Why a placement instead of raw matrix copies? Two skeletons never
    share a frame: the streamed bind is a T-pose in the app's calibration
    space, live frames arrive camera-solved (~180 degrees away), and the
    character stands somewhere else entirely. The placement - a vertical
    yaw (measured between the person's live stance and their own bind, so
    the camera solve is undone), the body height ratio as its scale, the
    streamed hips as its horizontal anchor and the grounded foot as its
    floor anchor - is the one correction that makes the copy land on the
    character. It is deliberately never tilted, so the person's own lean
    and crouch are copied as motion rather than absorbed into the frame.
    It is refitted on every connect and by 'Reset Character Neutral'.

    All math runs in each armature's own space, so moving or rotating
    either object in the viewport never disturbs the copy. This cannot be
    expressed with copy constraints (a rigid child of a streamed bone
    orbits that bone's pivot), so the follower writes the exact transform
    per frame instead."""

    def __init__(self, context, stream_rig):
        self.armature = stream_rig
        self.follow = getattr(context.scene, 'rgbmocap_follow_rig', None)
        self.targets = []
        self.carry = {}
        self.place = Matrix.Identity(4)
        self.captured = False
        if self.follow is None or self.follow.type != 'ARMATURE' or self.follow == stream_rig:
            self.follow = None
            return
        self.setup()
        prefs = addon_prefs(context)
        mode = prefs.retarget_mode if prefs is not None else 'AUTO'
        # The exact pose copy is only right when the character's rest frames are
        # the stream's bind frames. A rig with its own bone directions, roll or
        # proportions (carries far from identity) needs the joint-based retarget.
        self.joint_based = (mode == 'JOINTS'
                            or (mode == 'AUTO' and self.rest_mismatch()))
        self.clear_legacy_wiring(context)

    def rest_mismatch(self):
        worst = max((c.to_quaternion().angle for c in self.carry.values()), default=0.0)
        return worst > math.radians(2.0)

    def setup(self):
        """Read the tags, classify the chains, and derive the per-chain
        rest carries: the constant rest mapping that lets each followed
        joint replay the streamed local motion on the character's own
        axes. For a rig matching the stream skeleton every carry is
        identity; for a character restyled at rest (arms folded instead
        of a T-pose, rolled fingers) the carry absorbs exactly that rest
        difference, so the copied pose still lands joint-for-joint."""
        follow, stream = self.follow, self.armature
        linked = {}
        for pose_bone in follow.pose.bones:
            if LINK not in pose_bone.bone:
                continue
            name = str(pose_bone.bone[LINK]).strip().rstrip('*').strip()
            app = stream.pose.bones.get(name) if name else None
            if app is not None:
                linked[pose_bone.name] = (pose_bone, app)
        chain = set()
        for pose_bone, app in linked.values():
            parent = pose_bone.parent
            if parent is None or parent.name not in linked:
                continue
            parent_app = linked[parent.name][1]
            if app.parent is not None and app.parent.name == parent_app.name:
                chain.add(pose_bone.name)
        # Parents are written first: every target's basis is solved against
        # its parent's freshly written pose.
        depth = {}
        for pose_bone in follow.pose.bones:
            parent, level = pose_bone.parent, 0
            while parent is not None:
                parent, level = parent.parent, level + 1
            depth[pose_bone.name] = level
        self.targets = sorted(
            ((pose_bone, app, pose_bone.name in chain)
             for pose_bone, app in linked.values()),
            key=lambda target: depth.get(target[0].name, 0))
        # offset_char @ C @ streamed basis == streamed offset @ streamed
        # basis, so the chain reproduces the streamed joint exactly on the
        # character's own rest axes.
        for pose_bone, app, is_chain in self.targets:
            if not is_chain or app.parent is None:
                continue
            offset_char = (pose_bone.parent.bone.matrix_local.inverted()
                           @ pose_bone.bone.matrix_local)
            offset_stream = (app.parent.bone.matrix_local.inverted()
                             @ app.bone.matrix_local)
            self.carry[pose_bone.name] = offset_char.inverted() @ offset_stream

    def capture(self):
        """Fit the placement that carries the streamed skeleton onto the
        character. The pieces are deliberately independent and stable, and
        all are fitted on the stance bones only (hips, spine, head,
        shoulders, legs, feet - not the arm/hand subtrees, whose joints
        follow the person's stance rather than the frame):

          - rotation: two vertical yaws - the canonical one between the
            two skeletons' rest frames (bind vs character rest) plus the
            live one between the person's current stance and their own
            bind. Never tilted: the person's lean and crouch are copied
            as motion, not absorbed into the frame.
          - scale: the vertical span ratio of the two skeletons' stance
            joints (bind vs rest), pose-independent.
          - anchors: the streamed root joint gives the horizontal
            position (the character never slides around the scene), and
            the lowest stance joint - the grounded foot - gives the
            floor.

        Runs on the first apply(), after the stream pose has been written
        and the dependency graph updated: pose matrices only reflect
        written bases after that update (a capture at construction time
        would read the pose from before the stream's first frame)."""
        stance = stance_bones(self.armature)
        body = [(pose_bone, app) for pose_bone, app, _ in self.targets
                if app.name not in stance] or [(pose_bone, app)
                                               for pose_bone, app, _ in self.targets]
        bind = [app.bone.matrix_local.translation for _, app in body]
        live = [app.matrix.translation for _, app in body]
        rest = [pose_bone.bone.matrix_local.translation for pose_bone, _ in body]
        yaw_bind = fit_yaw(bind, rest)
        yaw_live = fit_yaw(live, bind)
        source_span = max(p.z for p in bind) - min(p.z for p in bind)
        target_span = max(p.z for p in rest) - min(p.z for p in rest)
        place = None
        if (yaw_bind is not None and yaw_live is not None
                and 1e-6 < source_span and 1e-6 < target_span):
            scale = min(4.0, max(0.25, target_span / source_span))
            yaw = yaw_bind + yaw_live
            cosine, sine = math.cos(yaw), math.sin(yaw)
            place = Matrix(((scale * cosine, -scale * sine, 0.0, 0.0),
                            (scale * sine, scale * cosine, 0.0, 0.0),
                            (0.0, 0.0, scale, 0.0),
                            (0.0, 0.0, 0.0, 1.0)))
            anchor = next((index for index, (_, app) in enumerate(body)
                           if app.parent is None), None)
            if anchor is None:
                source = Vector((0.0, 0.0, 0.0))
                target = Vector((0.0, 0.0, 0.0))
                for point, rest_point in zip(live, rest):
                    source += point
                    target += rest_point
                source, target = source / len(live), target / len(rest)
            else:
                source, target = live[anchor], rest[anchor]
            floor_source = min(live, key=lambda point: point.z)
            floor_target = min(rest, key=lambda point: point.z)
            placed_source = place @ source
            placed_floor = place @ floor_source
            place.translation = Vector((target.x - placed_source.x,
                                        target.y - placed_source.y,
                                        floor_target.z - placed_floor.z))
        if place is None:
            # Degenerate frame (person curled up, or a garbled first
            # frame): overlay the bind poses instead.
            place = fit_upright(bind, rest, yaw_bind if yaw_bind is not None else 0.0)
        self.place = place if place is not None else Matrix.Identity(4)
        self.captured = True

    def clear_legacy_wiring(self, context):
        """Remove constraint/helper wiring from add-on versions <= 1.5."""
        for pose_bone in self.follow.pose.bones:
            for constraint in [c for c in pose_bone.constraints
                               if c.name == 'RGB MoCap Link']:
                pose_bone.constraints.remove(constraint)
        helpers = [bone.name for bone in self.armature.data.bones
                   if bone.name.startswith(('rgbmocap_offset_', 'rgbmocap_xform_'))]
        if helpers:
            previous = context.view_layer.objects.active
            try:
                self.armature.select_set(True)
                context.view_layer.objects.active = self.armature
                with context.temp_override(
                        object=self.armature, active_object=self.armature,
                        selected_objects=[self.armature],
                        selected_editable_objects=[self.armature]):
                    bpy.ops.object.mode_set(mode='EDIT')
                    try:
                        for name in helpers:
                            self.armature.data.edit_bones.remove(
                                self.armature.data.edit_bones[name])
                    finally:
                        bpy.ops.object.mode_set(mode='OBJECT')
            finally:
                context.view_layer.objects.active = previous
                if previous is not None and previous.name in bpy.data.objects:
                    previous.select_set(False)

    def apply(self):
        """Copy each streamed bone onto its tagged character bone, one to
        one: every driven bone's pose equals the placement applied to its
        streamed bone's pose - joints and axes land exactly."""
        if not self.targets or self.armature.name not in bpy.data.objects:
            return
        if self.follow is None or self.follow.name not in bpy.data.objects:
            return
        if self.follow.mode != 'OBJECT':
            return
        if not self.captured:
            self.capture()
        if self.joint_based:
            self.apply_joints()
            return
        # Children are written as matrix_basis computed from their parent's
        # desired pose: pose_bone.matrix writes would silently compose with
        # the parent's not-yet-flushed transform (verified: the child's
        # value is not honored). The exact relation is
        #   M_child = M_parent @ (R_parent^-1 @ R_child) @ basis
        # so the basis is solved directly and no flush is needed.
        posed = {}
        for pose_bone, app, chain in list(self.targets):
            try:
                copied = self.place @ app.matrix
                parent = pose_bone.parent
                if chain and pose_bone.name in self.carry:
                    # a followed chain: the streamed local joint motion,
                    # mapped onto the character's own rest axes (identity
                    # for a rig matching the stream skeleton)
                    basis = self.carry[pose_bone.name] @ app.matrix_basis
                else:
                    rest = pose_bone.bone.matrix_local
                    if parent is None:
                        basis = rest.inverted() @ copied
                    else:
                        offset = parent.bone.matrix_local.inverted() @ rest
                        parent_pose = posed.get(parent.name)
                        if parent_pose is None:
                            parent_pose = parent.matrix.copy()
                        basis = offset.inverted() @ parent_pose.inverted() @ copied
                pose_bone.matrix_basis = basis
                posed[pose_bone.name] = copied
            except ReferenceError:
                self.targets.remove((pose_bone, app, chain))

    # ------------------------------------------------------- rest-aware retarget
    # The streamed bind skeleton and the character rig need not share bone axes:
    # the app's Hips bone points down-forward while a Mixamo-style rig points up,
    # legs may be rolled 180 degrees, hands rolled, etc. Copying pose matrices
    # then twists everything bound to those bones in every frame. This retarget
    # rebuilds every followed bone's rotation from the streamed JOINT positions
    # only - pelvis line, spine direction, limb bend planes, hand index-pinky
    # line, finger spread - so the character keeps its own rest axes, proportions
    # and pivots and merely performs the person's pose. Pure rotations: no stretch.
    NEXT = {'Hips': 'Spine', 'Spine': 'Spine1', 'Spine1': 'Spine2', 'Spine2': 'Neck',
            'Neck': 'Head'}
    for _side in ('Left', 'Right'):
        NEXT.update({_side + 'Shoulder': _side + 'Arm', _side + 'Arm': _side + 'ForeArm',
                     _side + 'ForeArm': _side + 'Hand', _side + 'Hand': _side + 'HandMiddle1',
                     _side + 'UpLeg': _side + 'Leg', _side + 'Leg': _side + 'Foot',
                     _side + 'Foot': _side + 'ToeBase'})
    FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')
    NEIGHBOUR = {'Thumb': 'Index1', 'Index': 'Middle1', 'Middle': 'Ring1',
                 'Ring': 'Pinky1', 'Pinky': 'Ring1'}
    # roll of a limb segment: the bend plane of its hinge (keyed by bone-name
    # suffix after the side). Upper arm and forearm share the elbow plane, thigh
    # and shin the knee plane, so the roll is continuous across each joint.
    HINGE = {'Arm': ('Arm', 'ForeArm'), 'ForeArm': ('Arm', 'ForeArm'),
             'UpLeg': ('UpLeg', 'Leg'), 'Leg': ('UpLeg', 'Leg'), 'Foot': ('Leg', 'Foot')}
    SPINE = ('Spine', 'Spine1', 'Spine2')
    PELVIS = ('Hips', 'Spine', 'LeftUpLeg', 'RightUpLeg')

    def heading(self):
        """Yaw carrying streamed directions into the character's space: the
        canonical one (pelvis bind layout vs the character's rest layout) plus
        the live one (pelvis at capture vs bind - undoes the camera solve).
        Pelvis joints only: leg and arm poses never bias the heading. Captured
        once, so later turning is copied as motion. Falls back to the placement."""
        pairs = [(app, pb) for pb, app, _ in self.targets if app.name in self.PELVIS]
        if len(pairs) >= 3:
            bind = [app.bone.matrix_local.translation for app, _ in pairs]
            rest = [pb.bone.matrix_local.translation for _, pb in pairs]
            if not hasattr(self, 'capture_live'):
                self.capture_live = [app.matrix.translation.copy() for app, _ in pairs]
            yaw_bind, yaw_live = fit_yaw(bind, rest), fit_yaw(self.capture_live, bind)
            if yaw_bind is not None and yaw_live is not None:
                return Matrix.Rotation(yaw_bind + yaw_live, 3, 'Z')
        return self.place.to_quaternion().to_matrix()

    def anat_frame(self, name, joint, far):
        """Orthonormal frame (x, y, z as columns) of bone `name` built from joint
        positions: y along the bone, x from an anatomical reference, z = x cross y.
        The same rule runs on the streamed live joints and on the character's
        rest joints, so bone-axis conventions cancel. None when the reference
        degenerates (caller falls back to a plain swing)."""
        try:
            return self._anat_frame(name, joint, far)
        except (KeyError, AttributeError, ValueError):
            return None                            # missing joint: plain swing

    def _anat_frame(self, name, joint, far):
        y = far(name) - joint(name)
        if y.length < 1e-9:
            return None
        y = y.normalized()
        side = 'Left' if name.startswith('Left') else 'Right'
        suffix = name[len(side):] if name.startswith(side) else name
        left = lambda a, b: joint(a) - joint(b)            # points to the body's left
        hips, shoulders = lambda: left('LeftUpLeg', 'RightUpLeg'), lambda: left('LeftArm', 'RightArm')
        x = None
        if name == 'Hips':
            x = hips()
        elif name in self.SPINE:
            f = {'Spine': 1 / 3, 'Spine1': 2 / 3, 'Spine2': 1.0}[name]
            x = hips() * (1 - f) + shoulders() * f
        elif name in ('Neck', 'Head'):
            x = shoulders()
        elif name.endswith('Shoulder'):
            x = joint('Neck') - joint('Spine')
        elif suffix in self.HINGE:                         # limb segment: bend plane
            first, second = (side + n for n in self.HINGE[suffix])
            try:
                d1 = far(first) - joint(first)
                d2 = far(second) - joint(second)
            except KeyError:
                return None
            n = d1.normalized().cross(d2.normalized()) if d1.length > 1e-9 and d2.length > 1e-9 \
                else Vector((0, 0, 0))
            if suffix == 'Foot':
                x = hips()                                 # ankle: lateral hinge
            else:
                # Roll reference of a limb segment = the direction it bends toward
                # (the elbow crease / the back of the knee). Unlike the hinge
                # normal it keeps the same anatomical meaning whether the arm
                # hangs or points up, so wrist roll (pronation) is consistent.
                try:
                    front = hips().cross(joint('Spine') - joint('Hips')).normalized()
                except KeyError:
                    front = Vector((0, 0, 0))
                fold = front if suffix in ('Arm', 'ForeArm') else -front   # elbows fold toward the front, knees toward the back
                fold = fold - y * fold.dot(y)                             # projected off the bone axis
                if fold.length < 0.1:
                    fold = (hips() if suffix in ('UpLeg', 'Leg') else shoulders())
                    fold = fold - y * fold.dot(y)
                crease = n.cross(y)                                       # where the segment actually deviates
                if crease.length < 1e-6:
                    crease = fold
                # a slight bend (splay, noise) must not define the roll: the bend
                # direction is trusted between ~10 and ~30 degrees of bend
                w = max(0.0, min(1.0, (n.length - 0.17) / 0.33))
                w = w * w * (3 - 2 * w)
                x = (1 - w) * fold.normalized() + w * crease.normalized()
        elif name.endswith('Hand'):
            x = joint(side + 'HandIndex1') - joint(side + 'HandPinky1')
        elif name.endswith('ToeBase'):
            x = hips()
        else:                                              # fingers: spread line to the neighbour
            finger = next((f for f in self.FINGERS if f in name), None)
            if finger is not None:
                base = side + 'Hand' + finger + '1'
                neighbour = side + 'Hand' + self.NEIGHBOUR[finger]
                try:
                    x = joint(neighbour) - joint(base)
                except KeyError:
                    x = None
        if x is None:
            return None
        x = x - y * x.dot(y)
        if x.length < 1e-6:
            return None
        x.normalize()
        return Matrix((x, y, x.cross(y))).transposed()

    def apply_joints(self):
        """Rest-aware copy: each followed bone is rotated from its rest so that it
        points where the streamed bone points (mapped by the pelvis heading),
        with its roll fixed by the anatomical reference. Pivots stay on the
        character's own joints, lengths are the character's own, and the root
        keeps its rest position plus the person's displacement from the capture."""
        follow, stream = self.follow, self.armature
        turn = self.heading()                           # stream armature space -> character space
        turn_q = turn.to_quaternion()
        scale = max(1e-6, abs(self.place.to_scale().x))
        linked = {pb.name: app for pb, app, _ in self.targets}
        if not hasattr(self, 'anchor_live'):
            root = next((app for _, app, _ in self.targets if app.parent is None), None)
            if root is None:
                return
            self.anchor_live = root.matrix.translation.copy()
        prefs = addon_prefs(bpy.context)
        smoothing = prefs.spine_smoothing if prefs is not None else 0.5
        sJ = lambda n: stream.pose.bones[n].matrix.translation
        rJ = lambda n: follow.data.bones[n].matrix_local.translation
        s_has = lambda n: n in stream.pose.bones
        r_has = lambda n: n in follow.data.bones

        def far(points, tails, children, has, n):
            """far joint of bone n: the anatomical next joint when the bone's own
            tail is not a joint (Hips, Hand...), else the child sitting at its
            tail, else its own tail"""
            nxt = self.NEXT.get(n)
            if nxt is not None and has(nxt):
                return points(nxt)
            tail = tails(n)
            kids = sorted((points(c) for c in children(n)), key=lambda p: (p - tail).length_squared)
            if kids and (kids[0] - tail).length < 0.3 * (tail - points(n)).length + 1e-4:
                return kids[0]
            return tail

        s_far0 = lambda n: far(sJ, lambda b: stream.pose.bones[b].tail,
                               lambda b: [c.name for c in stream.pose.bones[b].children], s_has, n)
        r_far = lambda n: far(rJ, lambda b: follow.data.bones[b].tail_local,
                             lambda b: [c.name for c in follow.data.bones[b].children], r_has, n)

        # optional spine smoothing: blend each spine bone's direction toward its
        # neighbours' average (softens the capture's S-curve on a straight rest spine)
        spine_dirs = {}
        if smoothing > 0.0:
            dirs = {n: (s_far0(n) - sJ(n)).normalized() for n in self.SPINE if s_has(n)}
            for n, own in dirs.items():
                others = [dirs[m] for m in self.SPINE if m != n and m in dirs
                          and (self.NEXT.get(m) == n or self.NEXT.get(n) == m)]
                if others:
                    target = own + sum(others, Vector((0, 0, 0)))
                    spine_dirs[n] = own.slerp(target.normalized(), smoothing)

        def s_far(n):
            if n in spine_dirs:
                return sJ(n) + spine_dirs[n] * (s_far0(n) - sJ(n)).length
            return s_far0(n)

        desired = {}          # name -> rotation 3x3 in character space
        posed = {}            # name -> desired pose matrix (character armature space)
        for pose_bone, app, chain in self.targets:
            name = pose_bone.name
            try:
                y_live = turn @ (s_far(app.name) - app.matrix.translation)
                y_rest = r_far(name) - rJ(name)
                frame_live = self.anat_frame(app.name, sJ, s_far)
                frame_rest = self.anat_frame(name, rJ, r_far)
                parent = pose_bone.parent
                parent_app = linked.get(parent.name) if parent is not None else None
                if frame_live is not None and frame_rest is not None:
                    desired[name] = (turn @ frame_live) @ frame_rest.transposed()
                else:
                    # degenerate reference (collinear...): swing from the parent's rotation
                    base = desired.get(parent.name) if parent_app is not None else Matrix.Identity(3)
                    if y_live.length > 1e-9 and y_rest.length > 1e-9:
                        desired[name] = (base @ y_rest.normalized()).rotation_difference(
                            y_live.normalized()).to_matrix() @ base
                    else:
                        desired[name] = base
                # desired pose matrix: character rest orientation rotated by the delta, head on
                # the character's own joint (parent's desired pose carries the offset)
                rot = desired[name] @ pose_bone.bone.matrix_local.to_3x3().normalized()
                pose = rot.to_4x4()
                parent = pose_bone.parent
                offset = parent.bone.matrix_local.inverted() @ pose_bone.bone.matrix_local \
                    if parent is not None else None
                if parent_app is not None:
                    head = posed[parent.name].to_3x3() @ offset.translation + posed[parent.name].translation
                elif parent is not None:
                    head = parent.matrix.to_3x3() @ offset.translation + parent.matrix.translation
                else:
                    head = pose_bone.bone.matrix_local.translation + turn_q @ (
                        (app.matrix.translation - self.anchor_live) * scale)
                pose.translation = head
                if parent is not None:
                    base = posed[parent.name] if parent_app is not None else parent.matrix
                    basis = offset.inverted() @ base.inverted() @ pose
                else:
                    basis = pose_bone.bone.matrix_local.inverted() @ pose
                pose_bone.matrix_basis = basis
                posed[name] = pose
            except ReferenceError:
                self.targets.remove((pose_bone, app, chain))

        # ---- pronation / supination: the hand's roll relative to the forearm's
        # hinge frame goes onto the forearm's twist helper bones (its own children
        # that are not linked and carry 'Twist' in their name; skin weights should
        # fade from the elbow to the wrist). The forearm bone itself keeps the
        # hinge roll, so the elbow side does not collapse.
        def roll(forearm, hand):
            v = hand.col[0] - forearm.col[1] * hand.col[0].dot(forearm.col[1])
            return math.atan2(v.dot(forearm.col[2]), v.dot(forearm.col[0]))
        linked_names = {pb.name for pb, _, _ in self.targets}
        for pose_bone, app, chain in list(self.targets):
            if not pose_bone.name.endswith('ForeArm'):
                continue
            side = 'Left' if pose_bone.name.startswith('Left') else 'Right'
            live = self.anat_frame(app.name, sJ, s_far)
            live_hand = self.anat_frame(app.name[:-7] + 'Hand', sJ, s_far)
            rest = self.anat_frame(pose_bone.name, rJ, r_far)
            rest_hand = self.anat_frame(side + 'Hand', rJ, r_far)
            if None in (live, live_hand, rest, rest_hand):
                continue
            twist = math.degrees(roll(live, live_hand) - roll(rest, rest_hand))
            twist = (twist + 180.0) % 360.0 - 180.0
            # twist helpers share the pronation in steps from the elbow to the wrist
            # (several helpers = small steps = little linear-blend collapse)
            helpers = [c for c in pose_bone.children_recursive
                       if 'twist' in c.name.lower() and c.name not in linked_names]
            seg = rJ(side + 'Hand') - rJ(pose_bone.name)
            helpers.sort(key=lambda h: (h.bone.head_local - rJ(pose_bone.name)).dot(seg))
            prev = 0.0
            for k, helper in enumerate(helpers):
                share = (k + 1) / len(helpers)
                helper.rotation_mode = 'QUATERNION'
                helper.rotation_quaternion = Quaternion((0.0, 1.0, 0.0), math.radians(twist * (share - prev)))
                prev = share


class RigTarget:

    def __init__(self, context, schema, live_objects=()):
        bones = schema['bones']
        if not 1 <= len(bones) <= 128:
            raise ValueError('Unsupported skeleton description')
        names, parents, binds = [], [], []
        for index, bone in enumerate(bones):
            name, parent, rows, length = bone
            if (not isinstance(name, str) or not 1 <= len(name.encode('utf-8')) <= 63
                    or '\0' in name or name in names or type(parent) is not int
                    or (parent != -1 if index == 0 else not 0 <= parent < index)
                    or not 0.0001 <= length <= 10 or len(rows) != 12
                    or not all(math.isfinite(x) for x in rows)):
                raise ValueError('Invalid bone description')
            bind = matrix(rows)
            axes = bind.to_3x3()
            if (abs(axes.determinant()-1) > 0.001 or
                    any(abs(axes.col[j].dot(axes.col[k])-(j == k)) > 0.001
                        for j in range(3) for k in range(3))):
                raise ValueError('Invalid rest rotation')
            names.append(name)
            parents.append(parent)
            binds.append((bind, length))

        key = sha256(json.dumps(bones, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
        actor = schema['actor']
        registry = registry_key(actor, key)
        collection = managed_collection(context.scene)
        obj = next((obj for obj in canonical_rigs(context.scene)
                    if obj[ACTOR] == actor and obj[SKELETON] == key), None)
        if obj is None:
            prefs = addon_prefs(context)
            if prefs is None or prefs.stable_rig:
                obj = claim_stale_rig(context, actor, key, names, live_objects)
        if obj is not None:
            if context.view_layer.objects.get(obj.name) is None:
                raise ValueError('The stream armature is excluded from this view layer.')
        else:
            if (collection is None or registry not in collection) and any(
                    rig[ACTOR] == actor and rig[SKELETON] == key for rig in tagged_rigs(context.scene)):
                raise ValueError('Several legacy armatures share this stream ID. Keep one before reconnecting.')
            obj = self.create_rig(context, collection, names, parents, binds, schema['name'])
            obj[OWNER], obj[ACTOR], obj[SKELETON] = True, actor, key
            for index, name in enumerate(names):
                obj.data.bones[name][BONE_INDEX] = index
        indexed = {bone[BONE_INDEX]: bone for bone in obj.data.bones if BONE_INDEX in bone}
        ordered = [indexed.get(i) for i in range(len(names))]
        if (len(indexed) != sum(BONE_INDEX in bone for bone in obj.data.bones)
                or not matching_hierarchy(ordered, parents)):
            raise ValueError('Stream armature hierarchy was edited. Restore its original parent links to reconnect.')
        actual = [bone.matrix_local.copy() for bone in ordered]
        self.object, self.names, self.parents = obj, [bone.name for bone in ordered], parents
        self.bind_inverse = [
            (actual[parent].inverted() @ actual[index] if parent >= 0 else actual[index]).inverted()
            for index, parent in enumerate(parents)]
        collection = managed_collection(context.scene)
        if collection is not None:
            collection[registry] = obj

    @staticmethod
    def create_rig(context, collection, names, parents, binds, actor_name):
        if collection is None:
            collection = bpy.data.collections.new(COLLECTION)
            collection[OWNER] = True
            context.scene.collection.children.link(collection)
        armature = bpy.data.armatures.new(actor_name)
        obj = bpy.data.objects.new(actor_name, armature)
        object_name = obj.name
        collection.objects.link(obj)
        obj.show_in_front = True
        armature.display_type = 'OCTAHEDRAL'
        previous = context.view_layer.objects.active
        try:
            if context.view_layer.objects.get(obj.name) is None:
                raise ValueError('The stream collection is excluded from this view layer.')
            obj.select_set(True)
            context.view_layer.objects.active = obj
            with context.temp_override(object=obj, active_object=obj,
                                       selected_objects=[obj], selected_editable_objects=[obj]):
                bpy.ops.object.mode_set(mode='EDIT')
                try:
                    for index, (bind, length) in enumerate(binds):
                        edit = armature.edit_bones.new(names[index])
                        edit.head = bind.translation
                        edit.tail = bind.translation + bind.to_3x3().col[1] * length
                        edit.align_roll(bind.to_3x3().col[2])
                        if parents[index] >= 0:
                            edit.parent = armature.edit_bones[names[parents[index]]]
                finally:
                    bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.armatures.remove(armature)
            raise
        finally:
            context.view_layer.objects.active = previous
            if object_name in bpy.data.objects:
                obj.select_set(False)
        return obj

    def basis(self, payload, offset):
        values = struct.unpack_from(f'<{len(self.names)*12}f', payload, offset)
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Invalid pose numbers.')
        matrices = [matrix(values[i:i+12]) for i in range(0, len(values), 12)]
        inverses = [pose.inverted() for pose in matrices]
        for i, parent in enumerate(self.parents):
            relative = inverses[parent] @ matrices[i] if parent >= 0 else matrices[i]
            yield self.bind_inverse[i] @ relative

    def apply(self, payload, offset):
        for name, basis in zip(self.names, self.basis(payload, offset)):
            self.object.pose.bones[name].matrix_basis = basis


class BakeJob:
    def __init__(self, context, rig, schema):
        self.scene = context.scene
        self.layer = context.view_layer
        self.rig = rig
        self.actor = schema['actor']
        self.key = rig.object[SKELETON]
        self.fields = []
        self.tracks = []
        self.previous = [None] * len(rig.names)
        for name in rig.names:
            bone = rig.object.pose.bones[name]
            mode = bone.rotation_mode
            prop = {'QUATERNION': 'rotation_quaternion',
                    'AXIS_ANGLE': 'rotation_axis_angle'}.get(mode, 'rotation_euler')
            channels = [('location', 3), (prop, 3 if prop == 'rotation_euler' else 4), ('scale', 3)]
            fields = [(bone.path_from_id(path), index) for path, size in channels for index in range(size)]
            self.fields.append((mode, fields))
            self.tracks.append([array('f') for _ in fields])
        self.times = array('f')
        self.interpolation = array('i')
        self.last_frame = -1
        self.count = None
        self.last_progress = time.monotonic()
        self.action = None
        self.curves = None

    def start(self, payload):
        meta = json.loads(payload)
        fps, count = float(meta['fps']), int(meta['frames'])
        if (meta['actor'] != self.actor or meta['rig'] != self.key or
                not math.isfinite(fps) or not 0 < fps <= 240 or not 1 <= count <= MAX_BAKE_FRAMES):
            raise ValueError('Unexpected bake source.')
        self.count = count
        self.rate = self.scene.render.fps / (self.scene.render.fps_base * fps)
        enums = bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items
        self.linear = enums['LINEAR'].value
        self.constant = enums['CONSTANT'].value

    def receive(self, payload):
        size = 4 + len(self.rig.names) * 48
        if self.count is None or not payload or len(payload) % size:
            raise ValueError('Invalid bake frame data.')
        for offset in range(0, len(payload), size):
            frame, = struct.unpack_from('<I', payload, offset)
            if not self.last_frame < frame < self.count:
                raise ValueError('Unexpected bake frame number.')
            if self.times and frame > self.last_frame + 1:
                self.interpolation[-1] = self.constant
            self.last_frame = frame
            self.times.append(1 + frame * self.rate)
            self.interpolation.append(self.linear)
            for i, basis in enumerate(self.rig.basis(payload, offset+4)):
                location, rotation, scale = basis.decompose()
                mode, _ = self.fields[i]
                previous = self.previous[i]
                if mode in ('QUATERNION', 'AXIS_ANGLE'):
                    if previous is not None and previous.dot(rotation) < 0:
                        rotation.negate()
                    self.previous[i] = rotation
                    values = tuple(rotation) if mode == 'QUATERNION' else (rotation.angle, *rotation.axis)
                else:
                    euler = rotation.to_euler(mode, previous) if previous is not None else rotation.to_euler(mode)
                    self.previous[i] = euler
                    values = tuple(euler)
                for track, value in zip(self.tracks[i], (*location, *values, *scale)):
                    track.append(value)

    def prepare_action(self):
        if not self.times:
            raise ValueError('There are no recorded frames to bake.')
        obj = self.rig.object
        self.action = bpy.data.actions.new(f'{obj.name} RGB MoCap')
        self.slot = self.action.slots.new('OBJECT', obj.name)
        strip = self.action.layers.new('Motion').strips.new(type='KEYFRAME')
        self.bag = strip.channelbag(self.slot, ensure=True)
        self.curves = iter((path, component, values) for (_, fields), tracks in zip(self.fields, self.tracks)
                           for (path, component), values in zip(fields, tracks))

    def write_curves(self, until):
        while time.perf_counter() < until:
            curve_data = next(self.curves, None)
            if curve_data is None:
                return True
            path, component, values = curve_data
            curve = self.bag.fcurves.new(path, index=component)
            curve.keyframe_points.add(len(self.times))
            coords = array('f', [0]) * (2 * len(self.times))
            coords[::2], coords[1::2] = self.times, values
            curve.keyframe_points.foreach_set('co', coords)
            curve.keyframe_points.foreach_set('interpolation', self.interpolation)
            curve.update()
        return False

    def check_context(self, context):
        obj = self.rig.object
        if (context.scene != self.scene or context.view_layer != self.layer or context.mode != 'OBJECT'
                or context.view_layer.objects.get(obj.name) != obj):
            raise ValueError('Bake stopped because the Blender scene or mode changed.')

    def commit(self):
        obj = self.rig.object
        if not obj.get(OWNER) or any(
                obj.pose.bones.get(name) is None or obj.pose.bones[name].rotation_mode != mode
                for name, (mode, _) in zip(self.rig.names, self.fields)):
            raise ValueError('The rig changed during baking.')
        animation = obj.animation_data_create()
        if animation.use_tweak_mode:
            raise ValueError('Exit NLA Tweak Mode before baking.')
        previous, slot = animation.action, animation.action_slot
        try:
            animation.action = self.action
            animation.action_slot = self.slot
        except (TypeError, RuntimeError):
            animation.action = previous
            if previous is not None:
                animation.action_slot = slot
            raise
        if previous is not None:
            previous.use_fake_user = True
        self.action = None
        forget_rig(self.scene, obj)
        del obj[OWNER]
        obj.hide_set(False)

    def cancel(self):
        if self.action is not None:
            bpy.data.actions.remove(self.action)


class Receiver:
    def __init__(self):
        self.sock = None
        self.data = bytearray()
        self.schemas = {}
        self.rigs = {}
        self.sequence = -1
        self.snapshot = None
        self.view_layer = None
        self.visible = None
        self.selected = None
        self.bake = None
        self.bake_pending = False
        self.bake_status = ''
        self.detached = set()
        self.scene_id = self.target_layer = None
        self.generation = 0
        self.selection_requested = False
        self.paused_for_context = False
        self.status = 'Disconnected'
        self.follower = None
        self.face_channels = {}
        self.face_values = {}
        self.face_status = ''
        self.last_redraw = 0.0
        self.pending_redraw = False

    def connect(self, port, context=None):
        self.close()
        self.sock = socket.create_connection(('127.0.0.1', port), timeout=.15)
        self.sock.setblocking(False)
        if context is not None:
            self.scene_id, self.target_layer = context.scene.session_uid, context.view_layer.name
        self.status = 'Connected · waiting for people'

    def close(self, status='Disconnected'):
        self.follower = None
        self.generation += 1
        if self.bake is not None:
            self.stop_bake('Bake stopped because the stream disconnected.')
        self.bake_pending = False
        self.detached.clear()
        self.face_channels.clear()
        self.face_values.clear()
        self.face_status = ''
        if self.sock is not None:
            self.sock.close()
        self.sock = None
        self.data.clear()
        self.schemas.clear()
        self.rigs.clear()
        self.sequence = -1
        self.snapshot = None
        self.view_layer = None
        self.visible = None
        self.selected = None
        self.scene_id = self.target_layer = None
        self.selection_requested = False
        self.paused_for_context = False
        self.status = status

    def in_target(self, context):
        return self.scene_id == context.scene.session_uid and self.target_layer == context.view_layer.name

    def bake_target(self, context):
        if (self.sock is None or self.bake_pending or self.bake is not None
                or context.mode != 'OBJECT' or not self.in_target(context)
                or self.view_layer != context.view_layer):
            return None
        targets = [(rig, self.schemas[slot]) for slot, rig in self.rigs.items()
                   if self.schemas[slot].get('bake') == 1]
        return next((pair for pair in targets if pair[0].object == context.active_object),
                    targets[0] if len(targets) == 1 else None)

    def request_bake(self, context):
        target = self.bake_target(context)
        if target is None:
            raise ValueError('Select an actively streaming armature in Object Mode.')
        job = BakeJob(context, *target)
        self.sock.sendall(b'B' + bytes.fromhex(job.actor) + bytes.fromhex(job.key))
        self.bake = job
        self.bake_pending = True
        self.bake_status = 'Requesting recorded motion…'

    def stop_bake(self, message):
        if self.bake is not None:
            self.bake.cancel()
        self.bake = None
        self.bake_status = message

    def bake_packet(self, kind, payload):
        job = self.bake
        if kind in (ord('F'), ord('Z')):
            self.bake_pending = False
        if job is None:
            return
        job.last_progress = time.monotonic()
        try:
            if kind == ord('H'):
                job.start(payload)
            elif kind == ord('D'):
                job.receive(payload)
                self.bake_status = f'Receiving motion · {len(job.times)} recorded frames'
            elif kind == ord('Z'):
                job.prepare_action()
                self.bake_status = 'Writing Blender keyframes…'
            else:
                self.stop_bake(payload.decode('utf-8', errors='replace'))
        except (ValueError, TypeError, KeyError, RuntimeError, ReferenceError, struct.error) as error:
            self.stop_bake(str(error))

    def advance_bake(self, context):
        job = self.bake
        if job is None:
            return False
        try:
            job.check_context(context)
            if job.curves is None:
                if time.monotonic() - job.last_progress > 15:
                    self.stop_bake('The app stopped sending bake frames. Reconnect to retry.')
                    return True
                return False
            if not job.write_curves(time.perf_counter() + .008):
                return True
            job.commit()
        except (ValueError, TypeError, RuntimeError, ReferenceError) as error:
            self.stop_bake(str(error))
            return True
        self.detached.add(job.actor)
        self.rigs = {slot: rig for slot, rig in self.rigs.items() if self.schemas[slot]['actor'] != job.actor}
        self.visible.discard(job.rig.object)
        self.bake = None
        self.bake_status = f'Baked {len(job.times)} frames · rig disconnected'
        try:
            self.sock.sendall(b'A' + bytes.fromhex(job.actor))
        except OSError:
            self.close('Stream stopped after baking.')
        return True

    def face_targets(self, context, rig):
        """(meshes, jaw) driven by face channels on the followed rig: every mesh bound
        to the rig (child object or armature modifier) that owns shape keys named
        after ARKit channels, and the rig's unlinked Jaw bone. Cached per rig."""
        stamp = (rig.name, len(rig.pose.bones), len(getattr(self, 'face_channels', ())) )
        cache = getattr(self, '_face_cache', None)
        if cache is not None and cache[0] == stamp:
            try:
                return cache[1]
            except ReferenceError:
                pass
        channels = {n.lower().replace('_', ''): n for n in self.face_channels.get(next(iter(self.face_values), ''), ())}
        meshes = []
        candidates = set(rig.children)
        for ob in context.scene.objects:
            if ob.type == 'MESH' and any(getattr(m, 'object', None) is rig for m in ob.modifiers if m.type == 'ARMATURE'):
                candidates.add(ob)
        face_object = getattr(context.scene, 'rgbmocap_face_object', None)
        for ob in candidates:
            if ob.type != 'MESH' or ob.data.shape_keys is None or ob is face_object:
                continue
            names = {k.name.lower().replace('_', '') for k in ob.data.shape_keys.key_blocks}
            if any(n in names for n in channels):
                meshes.append(ob)
        jaw = rig.pose.bones.get('Jaw')
        if jaw is None:
            jaw = next((pb for pb in rig.pose.bones if pb.bone.get('rgbmocap_face_jaw')), None)
        self._face_cache = (stamp, (meshes, jaw))
        return meshes, jaw

    def drive_keys(self, ob, channels, values):
        """write channel values into matching shape keys of ob; returns matched count"""
        blocks = {k.name: k for k in ob.data.shape_keys.key_blocks}
        fallback = {}
        for name, key in blocks.items():
            fallback.setdefault(name.lower().replace('_', ''), key)
        matched = 0
        changed = False
        for name, value in zip(channels, values):
            key = blocks.get(name) or fallback.get(name.lower().replace('_', ''))
            if key is None:
                continue
            value = max(0., min(1., float(value)))
            if abs(key.value - value) > 1e-4:
                key.value = value
                changed = True
            matched += 1
        return matched, changed

    def apply_face(self, context):
        """Drive the face from 'E' packets: the chosen Face object's shape keys (as
        before) and, when enabled, the followed character itself — shape keys named
        after ARKit channels on its bound meshes (eyes: blink, look, wide...) and its
        Jaw bone from jawOpen (mouthClose closes it, jawLeft/jawRight swing it)."""
        if not self.face_values:
            self.face_status = ''
            return False
        actor = next(iter(self.face_values))
        channels = self.face_channels.get(actor)
        values = self.face_values.get(actor)
        if not channels:
            self.face_status = ''
            return False
        values = values or (0.,) * len(channels)
        prefs = addon_prefs(context)
        changed = False
        report = []
        target = getattr(context.scene, 'rgbmocap_face_object', None)
        if target is not None and target.type == 'MESH' and target.data.shape_keys is not None:
            matched, ch = self.drive_keys(target, channels, values)
            changed |= ch
            report.append(f'{target.name}: {matched}/{len(channels)}' if matched
                          else 'no matching shape keys on ' + target.name)
        follower = self.follower
        if (prefs is None or prefs.face_character) and follower is not None and follower.follow is not None \
                and follower.follow.type == 'ARMATURE':
            rig = follower.follow
            try:
                meshes, jaw = self.face_targets(context, rig)
            except ReferenceError:
                meshes, jaw = [], None
            for ob in meshes:
                try:
                    matched, ch = self.drive_keys(ob, channels, values)
                except ReferenceError:
                    continue
                changed |= ch
                if matched:
                    report.append(f'{ob.name} ({matched} keys)')
            if jaw is not None and jaw.name not in {pb.name for pb, _, _ in follower.targets}:
                ch = self.drive_jaw(jaw, channels, values, prefs)
                changed |= ch
                if ch is not None:
                    report.append(f'Jaw ({jaw.name})')
        self.face_status = 'Face: ' + ' · '.join(report) if report else 'Face: no matching shape keys'
        return changed

    def drive_jaw(self, jaw, channels, values, prefs):
        """rotate an unlinked Jaw bone from jawOpen / mouthClose / jawLeft / jawRight.
        The hinge axis is the rig's X axis (ear to ear) in the bone's rest frame."""
        mix = dict(zip(channels, values))
        opening = max(0., min(1., mix.get('jawOpen', 0.) - 0.6 * mix.get('mouthClose', 0.)))
        swing = max(-1., min(1., mix.get('jawLeft', 0.) - mix.get('jawRight', 0.)))
        angle = math.radians((prefs.jaw_angle if prefs is not None else 30.) * opening)
        swing = math.radians((prefs.jaw_angle if prefs is not None else 30.) * 0.4 * swing)
        rest = jaw.bone.matrix_local.to_3x3()
        hinge = rest.inverted() @ Vector((1.0, 0.0, 0.0))
        up = rest.inverted() @ Vector((0.0, 0.0, 1.0))
        if hinge.length < 1e-6 or up.length < 1e-6:
            return None
        q = Quaternion(hinge.normalized(), angle) @ Quaternion(up.normalized(), swing)
        jaw.rotation_mode = 'QUATERNION'
        if jaw.rotation_quaternion.rotation_difference(q).angle > 1e-4:
            jaw.rotation_quaternion = q
            return True
        return False

    def apply(self, context, payload):
        sequence, count = SNAPSHOT.unpack_from(payload)
        if sequence <= self.sequence:
            return False
        if count > MAX_ACTORS:
            raise ValueError('Too many people in stream.')
        offset = SNAPSHOT.size
        entries = {}
        for _ in range(count):
            slot, _frame = ACTOR_FRAME.unpack_from(payload, offset)
            schema = self.schemas[slot]
            offset += ACTOR_FRAME.size
            end = offset + len(schema['bones']) * 48
            if slot in entries or end > len(payload):
                raise ValueError('Invalid pose size or slot.')
            entries[slot] = offset
            offset = end
        selected = None
        if offset < len(payload):
            total, = SELECTION_COUNT.unpack_from(payload, offset)
            offset += SELECTION_COUNT.size
            if total > MAX_ACTORS or len(payload) != offset + total * ACTOR_ID_BYTES:
                raise ValueError('Invalid stream selection.')
            selected = {payload[start:start + ACTOR_ID_BYTES].hex()
                        for start in range(offset, len(payload), ACTOR_ID_BYTES)}

        if selected is not None:
            self.detached.intersection_update(selected)
        visible = set()
        live = {}
        for slot, offset in entries.items():
            if self.schemas[slot]['actor'] in self.detached:
                continue
            rig = self.rigs.get(slot)
            if rig is None:
                rig = RigTarget(context, self.schemas[slot],
                                {r.object for r in self.rigs.values()})
            rig.apply(payload, offset)
            live[slot] = rig
            visible.add(rig.object)
        self.rigs = live
        follow = getattr(context.scene, 'rgbmocap_follow_rig', None)
        if (follow is None or follow.type != 'ARMATURE') and live:
            # Follow Rig unset: adopt the character armature whose own
            # bones carry rgbmocap_link tags, so a rigged, mesh-bound
            # character works without any panel setup.
            detected = detect_follow_rig(
                context, {rig.object for rig in live.values()})
            if detected is not None:
                try:
                    context.scene.rgbmocap_follow_rig = detected
                except (TypeError, RuntimeError):
                    detected = None
            follow = detected
        if follow is not None and follow.type == 'ARMATURE':
            if (self.follower is None
                    or self.follower.armature.name not in bpy.data.objects
                    or self.follower.follow is not follow
                    or not any(rig.object is self.follower.armature for rig in live.values())):
                self.follower = next(
                    (Follower(context, rig.object) for rig in live.values()), None)
            if self.follower is not None and self.follower.targets:
                context.view_layer.update()
                self.follower.apply()
        else:
            self.follower = None
        if self.visible != visible:
            prefs = addon_prefs(context)
            if prefs is not None and prefs.hide_lost_rig:
                # Optional: hide stream rigs whose person is not tracked right
                # now. Off by default - a live-streamed character should keep
                # its last pose when tracking drops instead of vanishing.
                for obj in canonical_rigs(context.scene):
                    if context.view_layer.objects.get(obj.name) == obj and obj.hide_get() == (obj in visible):
                        obj.hide_set(obj not in visible)
            self.visible = visible
        self.sequence = sequence
        self.selected = selected
        self.status = f'Connected · {count} people' if count else 'Connected · waiting for people'
        return True

    def tick(self, context):
        if self.sock is None:
            return False
        try:
            if self.scene_id is None:
                self.scene_id, self.target_layer = context.scene.session_uid, context.view_layer.name
            redraw = self.advance_bake(context)
            if self.sock is None:
                return True
            try:
                if len(self.data) < LIMIT:
                    chunk = self.sock.recv(256 * 1024)
                    if not chunk:
                        self.close('Stream stopped in RGB MoCap')
                        return True
                    self.data.extend(chunk)
            except BlockingIOError:
                pass
            stop = time.perf_counter() + .004
            while len(self.data) >= 5 and time.perf_counter() < stop:
                size, = struct.unpack_from('<I', self.data)
                if not 2 <= size <= LIMIT:
                    raise ValueError('Invalid stream message size.')
                if len(self.data) < size+4:
                    break
                kind = self.data[4]
                payload = bytes(self.data[5:size+4])
                del self.data[:size+4]
                if kind == ord('R'):
                    schema = json.loads(payload)
                    slot = schema['slot']
                    if (schema['version'] != 2 or type(slot) is not int or not 1 <= slot <= MAX_ACTORS
                            or not isinstance(schema['actor'], str) or len(schema['actor']) != 64
                            or not isinstance(schema['name'], str) or not 1 <= len(schema['bones']) <= 128):
                        raise ValueError('Invalid stream rig declaration.')
                    self.schemas[slot] = schema
                    if schema.get('selection') == 1 and not self.selection_requested:
                        self.sock.sendall(b'V')
                        self.selection_requested = True
                    self.rigs.pop(slot, None)
                    self.snapshot = None
                elif kind == ord('C'):
                    schema = json.loads(payload)
                    if (not isinstance(schema.get('actor'), str) or len(schema['actor']) != 64
                            or not isinstance(schema.get('channels'), list)
                            or not 1 <= len(schema['channels']) <= 128):
                        raise ValueError('Invalid face channel declaration.')
                    self.face_channels[schema['actor']] = schema['channels']
                elif kind == ord('E'):
                    actor = payload[:ACTOR_ID_BYTES].hex()
                    count, = FACE_VALUES.unpack_from(payload, ACTOR_ID_BYTES)
                    if len(payload) != ACTOR_ID_BYTES + FACE_VALUES.size + 4 * count:
                        raise ValueError('Invalid face values packet.')
                    self.face_values[actor] = (
                        struct.unpack_from(f'<{count}f', payload, ACTOR_ID_BYTES + FACE_VALUES.size)
                        if count else None)
                elif kind == ord('S'):
                    self.snapshot = payload
                elif kind in (ord('H'), ord('D'), ord('Z'), ord('F')):
                    self.bake_packet(kind, payload)
                    redraw = True
                else:
                    raise ValueError('Unexpected stream message.')
            if len(self.data) > 2*LIMIT:
                raise ValueError('Sender exceeded receive limit.')
            if not self.in_target(context):
                if not self.paused_for_context:
                    self.paused_for_context = True
                    self.status = 'Paused · return to the connected scene and view layer'
                    return True
                return redraw
            if self.paused_for_context:
                self.paused_for_context = False
                self.sequence = -1
            if context.mode != 'OBJECT':
                self.rigs.clear()
                self.sequence = -1
                return False
            if context.view_layer != self.view_layer:
                self.view_layer = context.view_layer
                self.rigs.clear()
                self.sequence = -1
                self.visible = None
            updated = self.snapshot is not None and self.apply(context, self.snapshot)
            # Re-assert the character retarget every tick: direct pose writes
            # are transient, so a timeline scrub or any animation
            # re-evaluation of the character's own action must be repaired
            # on the next tick (constraints did this implicitly; writes do
            # not).
            if self.follower is not None and self.follower.targets:
                self.follower.apply()
                updated = True
            face_updated = self.apply_face(context)
            return redraw or updated or face_updated
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, ReferenceError, struct.error) as error:
            self.close(str(error))
            return True


def matching_hierarchy(bones, parents):
    return all(bone is not None for bone in bones) and all(
        bone.parent == (bones[parent] if parent >= 0 else None)
        for bone, parent in zip(bones, parents))


def matrix(values):
    return Matrix((values[:4], values[4:8], values[8:12], (0, 0, 0, 1)))


receiver = Receiver()


def addon_prefs(context):
    """This add-on's preferences, robust to how the module was loaded."""
    key = __package__ or __name__
    try:
        return context.preferences.addons[key].preferences
    except (AttributeError, KeyError, TypeError):
        return None


# ------------------------------------------------------------- one-click

class Launcher:
    """Installs, starts and supervises RGB MoCap Live from inside Blender.

    Phases: idle -> installing -> launching -> running. The app is launched
    with --autostart so it assigns the camera, starts tracking and opens
    the Blender stream by itself; this side keeps retrying the connection
    until the app's listener is up.
    """

    def __init__(self):
        self.phase = 'idle'
        self.process = None
        self.installer = None
        self.reader = None
        self.log = collections.deque(maxlen=200)
        self.attempts = 0
        self.port = PORT
        self.error = ''

    def busy(self):
        return self.phase not in ('idle',)

    def note(self, line):
        self.log.append(str(line).rstrip()[-160:])

    def runtime_python(self, root):
        candidates = ('runtime/bin/python3', 'runtime/bin/python3.10',
                      'runtime/python.exe')
        for name in candidates:
            path = os.path.join(root, name)
            if os.path.isfile(path):
                return path
        return None

    def installer_command(self, root):
        if os.name == 'nt':
            return ['cmd.exe', '/c', 'install.cmd']
        return ['bash', 'install.sh']

    def _spawn(self, command, cwd, env):
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
        return subprocess.Popen(command, cwd=cwd, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf8', errors='replace',
                                bufsize=1, creationflags=flags)

    def start(self, context):
        prefs = addon_prefs(context)
        root = bpy.path.abspath(prefs.repo_path) if prefs else ''
        if not root or not os.path.isfile(os.path.join(root, 'launch_live.py')) \
                or not os.path.isdir(os.path.join(root, 'mocap')):
            self.error = 'Set the RGB MoCap Live folder in the add-on preferences first.'
            return False
        self.error = ''
        self.attempts = 0
        self.port = context.window_manager.rgbmocap_bone_stream_port
        self.root = root
        python = self.runtime_python(root)
        if python is None:
            self.phase = 'installing'
            self.note('Installing the RGB MoCap Live runtime (first run downloads several GB)...')
            try:
                self.installer = self._spawn(self.installer_command(root), root, dict(os.environ))
            except OSError as error:
                self.phase = 'idle'
                self.error = f'Cannot run the installer: {error}'
                return False
            self._read_into(self.installer, self._installer_done)
        else:
            self._launch(python)
        return True

    def _read_into(self, process, on_exit):
        def reader():
            try:
                for line in process.stdout:
                    self.note(line)
            except (OSError, ValueError):
                pass
            finally:
                try:
                    process.stdout.close()
                except OSError:
                    pass
                on_exit(process)
        self.reader = threading.Thread(target=reader, daemon=True)
        self.reader.start()

    def _installer_done(self, process):
        code = process.wait()
        if self.phase != 'installing':
            return
        python = self.runtime_python(self.root) if code == 0 else None
        if python is None:
            self.phase = 'idle'
            self.error = 'Installation failed. See the log; rerun Start to retry.'
            return
        self._launch(python)

    def _launch(self, python):
        prefs = addon_prefs(bpy.context)
        camera = prefs.camera if prefs else 0
        face = (not prefs.disable_face) if prefs else True
        face_camera = prefs.face_camera if prefs and prefs.face_camera >= 0 else camera
        command = [python, '-I', '-X', 'utf8', '-u', '-B', 'launch_live.py',
                   '--autostart', '--blender-port', str(self.port),
                   '--camera', str(camera), '--face-camera', str(face_camera)]
        if not face:
            command.append('--no-face')
        env = dict(os.environ)
        env.update(RGB_MOCAP_MANAGED='1', RGB_MOCAP_DATA=self.root,
                   PYTHONDONTWRITEBYTECODE='1')
        try:
            self.process = self._spawn(command, self.root, env)
        except OSError as error:
            self.phase = 'idle'
            self.error = f'Cannot start RGB MoCap Live: {error}'
            return
        self.phase = 'running'
        self.note('RGB MoCap Live started; waiting for the stream...')
        self._read_into(self.process, lambda process: self.note(
            f'RGB MoCap Live exited with code {process.wait()}.'))

    def connect_attempt(self, context):
        """One auto-connect try while the app is coming up."""
        if receiver.sock is None:
            self.attempts += 1
            try:
                receiver.connect(self.port, context)
                if not bpy.app.timers.is_registered(tick):
                    bpy.app.timers.register(tick)
                self.note('Connected to RGB MoCap Live.')
            except OSError:
                pass
        if receiver.sock is not None or self.attempts >= 480:
            return None
        return 0.5

    def stop(self):
        for process, attribute in ((self.process, 'process'), (self.installer, 'installer')):
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        process.kill()
                        process.wait(timeout=3)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            setattr(self, attribute, None)
        self.phase = 'idle'
        self.attempts = 0


launcher = Launcher()


def launcher_tick():
    """Drives the one-click phases inside Blender's main thread."""
    context = bpy.context
    try:
        if launcher.phase == 'running':
            interval = launcher.connect_attempt(context)
            if receiver.sock is None and launcher.process is not None \
                    and launcher.process.poll() is not None:
                launcher.phase = 'idle'
                launcher.error = 'RGB MoCap Live exited during startup. See the log.'
                return None
            return interval
    except Exception as error:  # never kill the Blender timer loop
        launcher.error = str(error)
    return 0.5


def tick():
    if receiver.tick(bpy.context):
        receiver.pending_redraw = True
    # Cap viewport redraws near 30 fps: weak CPUs spend far more time
    # redrawing Blender than streaming. Updates are merged, never dropped.
    if receiver.pending_redraw and time.perf_counter() - receiver.last_redraw >= 0.033:
        receiver.pending_redraw = False
        receiver.last_redraw = time.perf_counter()
        if bpy.context.screen:
            for area in bpy.context.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
    return 0.02 if receiver.sock is not None else None


def stop_timer():
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)


def inactive_rigs(context):
    if receiver.sock is not None:
        # A missing pose can be a gap in a checked person's take.
        if receiver.selected is None or not receiver.in_target(context):
            return None
        selected, visible = receiver.selected, receiver.visible
    else:
        selected, visible = (), ()
    candidates = {obj for obj in canonical_rigs(context.scene)
            if obj.get(ACTOR) not in selected and obj not in visible
            and obj.library is None and len(obj.users_scene) == 1}
    users = bpy.data.user_map(subset=candidates) if candidates else {}
    return sorted((obj for obj in candidates if obj.override_library is None
                   and all(isinstance(user, (bpy.types.Collection, bpy.types.Scene))
                           for user in users.get(obj, ()))), key=lambda obj: obj.name)


@persistent
def before_load(_):
    stop_timer()
    launcher.stop()
    receiver.close()
    receiver.object = None


@persistent
def after_load(_scene):
    """Auto-start everything when a file saved with auto-start enabled opens:
    launches the RGB MoCap Live app (which assigns cameras, starts tracking
    and streams back), then connects - zero clicks for a VTubing scene."""
    def start():
        try:
            context = bpy.context
            if not context.scene.get('rgbmocap_autostart') or launcher.busy():
                return None
            prefs = addon_prefs(context)
            root = bpy.path.abspath(prefs.repo_path) if prefs else ''
            if not root or not os.path.isfile(os.path.join(root, 'launch_live.py')):
                launcher.error = ('Auto-start skipped: set the RGB MoCap Live folder '
                                  'in the add-on preferences first.')
                return None
            if launcher.start(context):
                if not bpy.app.timers.is_registered(launcher_tick):
                    bpy.app.timers.register(launcher_tick, first_interval=0.2, persistent=True)
        except Exception as error:  # never kill the Blender timer loop
            launcher.error = str(error)
        return None
    bpy.app.timers.register(start, first_interval=1.0)


@persistent
def after_undo(_):
    receiver.generation += 1
    receiver.rigs.clear()
    receiver.view_layer = None
    receiver.selected = None


class RGBMOCAP_OT_BoneStreamConnect(bpy.types.Operator):
    bl_idname = 'rgbmocap_bone_stream.connect'
    bl_label = 'Connect'

    def execute(self, context):
        try:
            receiver.connect(context.window_manager.rgbmocap_bone_stream_port, context)
        except OSError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if not bpy.app.timers.is_registered(tick):
            bpy.app.timers.register(tick)
        return {'FINISHED'}


class RGBMOCAP_OT_OneClickStart(bpy.types.Operator):
    """Install (if needed), launch and connect to RGB MoCap Live in one press.

    The app assigns the camera, starts live tracking and streams Person 1
    back into Blender; the streaming rig is created automatically on
    connect. Face expressions drive the shape keys of the chosen face
    object."""
    bl_idname = 'rgbmocap_bone_stream.one_click_start'
    bl_label = 'Start Everything (Live)'

    def execute(self, context):
        if launcher.busy():
            self.report({'WARNING'}, 'One-click is already running.')
            return {'CANCELLED'}
        if not launcher.start(context):
            self.report({'ERROR'}, launcher.error or 'Cannot start RGB MoCap Live.')
            return {'CANCELLED'}
        if not bpy.app.timers.is_registered(launcher_tick):
            bpy.app.timers.register(launcher_tick, first_interval=0.2, persistent=True)
        return {'FINISHED'}


class RGBMOCAP_OT_OneClickStop(bpy.types.Operator):
    bl_idname = 'rgbmocap_bone_stream.one_click_stop'
    bl_label = 'Stop Everything'

    def execute(self, context):
        launcher.stop()
        stop_timer()
        receiver.close()
        self.report({'INFO'}, 'RGB MoCap Live stopped.')
        return {'FINISHED'}


class RGBMOCAP_OT_BoneStreamDisconnect(bpy.types.Operator):
    bl_idname = 'rgbmocap_bone_stream.disconnect'
    bl_label = 'Disconnect'

    def execute(self, context):
        stop_timer()
        receiver.close()
        return {'FINISHED'}


class RGBMOCAP_OT_BoneStreamClean(bpy.types.Operator):
    bl_idname = 'rgbmocap_bone_stream.clean'
    bl_label = 'Clean'
    bl_description = 'Remove RGB MoCap person rigs outside the current stream'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def candidates(self, context):
        rigs = inactive_rigs(context)
        if rigs is None:
            self.report({'WARNING'}, 'Waiting for the current stream selection. Restart RGB MoCap if needed.')
        elif not rigs:
            self.report({'INFO'}, 'No inactive RGB MoCap rigs to clean.')
        return rigs

    def invoke(self, context, event):
        rigs = self.candidates(context)
        if not rigs:
            return {'CANCELLED'}
        self.confirmed_rigs = {obj.session_uid for obj in rigs}
        self.confirmed_context = (receiver.generation, context.scene.session_uid, context.view_layer.name)
        message = (f'Remove {len(rigs)} inactive RGB MoCap rig(s) from this scene?' if receiver.sock else
                   f'Stream is disconnected. Remove all {len(rigs)} eligible RGB MoCap rig(s) from this scene?')
        return context.window_manager.invoke_confirm(self, event, title='Clean RGB MoCap Rigs',
                                                     message=message, confirm_text='Remove')

    def execute(self, context):
        confirmation = getattr(self, 'confirmed_context', None)
        if context.mode != 'OBJECT' or (confirmation is not None and confirmation != (
                receiver.generation, context.scene.session_uid, context.view_layer.name)):
            self.report({'WARNING'}, 'Connection or scene changed. Open Clean again.')
            return {'CANCELLED'}
        rigs = self.candidates(context)
        if not rigs:
            return {'CANCELLED'}
        confirmed = getattr(self, 'confirmed_rigs', None)
        removed = 0
        for obj in rigs:
            if confirmed is not None and obj.session_uid not in confirmed:
                continue
            armature = obj.data
            forget_rig(context.scene, obj)
            bpy.data.objects.remove(obj, do_unlink=True)
            if armature.users == 0 and armature.library is None:
                bpy.data.armatures.remove(armature)
            removed += 1
        self.report({'INFO'}, f'Removed {removed} inactive RGB MoCap rig(s).')
        return {'FINISHED'} if removed else {'CANCELLED'}


class RGBMOCAP_OT_BoneStreamNeutral(bpy.types.Operator):
    """Re-fit the copy placement from the streamed person's current stance:
    the character re-references itself on the next streamed frame"""
    bl_idname = 'rgbmocap_bone_stream.reset_neutral'
    bl_label = 'Reset Character Neutral'

    @classmethod
    def poll(cls, context):
        return receiver.sock is not None

    def execute(self, context):
        receiver.follower = None
        self.report({'INFO'}, 'Character neutral recaptured from the live pose.')
        return {'FINISHED'}


class RGBMOCAP_OT_BoneStreamBake(bpy.types.Operator):
    bl_idname = 'rgbmocap_bone_stream.bake'
    bl_label = 'Bake'
    bl_description = 'Bake all recorded motion to the selected streaming rig and detach it'

    @classmethod
    def poll(cls, context):
        return receiver.bake_target(context) is not None

    def execute(self, context):
        try:
            receiver.request_bake(context)
        except (OSError, ValueError, RuntimeError, ReferenceError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class RGBMOCAP_PT_BoneStream(bpy.types.Panel):
    bl_label = 'RGB MoCap Bone Stream'
    bl_idname = 'RGBMOCAP_PT_bone_stream'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'RGB MoCap'

    def draw(self, context):
        layout = self.layout
        box = layout.box()
        box.label(text='One-Click Live', icon='PLAY')
        # Settings live right here in the panel too — no need to hunt for
        # them in Preferences > Add-ons (they exist there as well).
        prefs = addon_prefs(context)
        if prefs is not None:
            box.prop(prefs, 'repo_path')
            if not launcher.busy():
                row = box.row(align=True)
                row.prop(prefs, 'camera')
                row.prop(prefs, 'face_camera')
        if launcher.busy():
            box.operator('rgbmocap_bone_stream.one_click_stop', icon='PAUSE')
            box.label(text=f'Status: {launcher.phase}')
        else:
            box.operator('rgbmocap_bone_stream.one_click_start', icon='PLAY')
            box.prop(context.scene, 'rgbmocap_autostart')
        if launcher.error:
            box.label(text=launcher.error, icon='ERROR')
        for line in list(launcher.log)[-4:]:
            box.label(text=line)
        layout.separator()
        layout.prop(context.scene, 'rgbmocap_face_object')
        layout.prop(context.scene, 'rgbmocap_follow_rig')
        layout.operator('rgbmocap_bone_stream.reset_neutral')
        if receiver.follower is not None and receiver.follower.targets:
            layout.label(text='Retarget: ' + ('joint positions (rest-aware)'
                                              if receiver.follower.joint_based else 'pose copy (exact)'),
                         icon='BONE_DATA')
        if receiver.face_status:
            layout.label(text=receiver.face_status)
        layout.separator()
        layout.prop(context.window_manager, 'rgbmocap_bone_stream_port')
        layout.operator('rgbmocap_bone_stream.disconnect' if receiver.sock else 'rgbmocap_bone_stream.connect')
        layout.operator('rgbmocap_bone_stream.bake')
        clean_row = layout.row()
        clean_row.operator_context = 'INVOKE_DEFAULT'
        clean_row.operator('rgbmocap_bone_stream.clean')
        layout.label(text=receiver.status)
        if receiver.bake_status:
            layout.label(text=receiver.bake_status)


class RGBMOCAP_Preferences(bpy.types.AddonPreferences):
    # Single-file installs have __package__ == '' (top-level module), which leaves
    # the preferences unattached; fall back to __name__ in that case.
    bl_idname = __package__ or __name__

    repo_path: bpy.props.StringProperty(
        name='RGB MoCap Live folder',
        description='Checkout of the RGB MoCap Live repository (contains launch_live.py)',
        subtype='DIR_PATH')
    camera: bpy.props.IntProperty(
        name='Body camera', default=0, min=0, max=15,
        description='Webcam index the one-click launch assigns to body tracking')
    face_camera: bpy.props.IntProperty(
        name='Face camera', default=-1, min=-1, max=15,
        description='Separate webcam for face expressions; -1 uses the body camera')
    disable_face: bpy.props.BoolProperty(
        name='Disable face tracking', default=False,
        description='One-click launch starts without the face worker')
    stable_rig: bpy.props.BoolProperty(
        name='Stable stream rig', default=True,
        description='Reuse the same stream armature when the app restarts and '
                    'assigns a new person id, so retarget constraints keep working')
    hide_lost_rig: bpy.props.BoolProperty(
        name='Hide rig while tracking is lost', default=False,
        description='Off: the rig keeps its last pose when tracking drops '
                    '(recommended for live streaming)')
    retarget_mode: bpy.props.EnumProperty(
        name='Retarget', default='AUTO',
        items=(('AUTO', 'Auto', 'Joint positions when the character rest differs from the stream bind '
                             '(own bone axes, roll or proportions); exact pose copy otherwise'),
               ('JOINTS', 'Joint positions', 'Rebuild rotations from the streamed joint positions: '
                                              'the character keeps its own axes, lengths and pivots'),
               ('COPY', 'Pose copy', 'Copy the streamed pose matrices exactly: only for rigs cloned '
                                     'from the stream skeleton')))
    spine_smoothing: bpy.props.FloatProperty(
        name='Spine smoothing', default=0.5, min=0.0, max=1.0,
        description='Joint-position retarget: blend each streamed spine direction toward its '
                    'neighbours (softens the capture S-curve on a straight rest spine); 0 = exact')
    face_character: bpy.props.BoolProperty(
        name='Drive the followed character face', default=True,
        description='Face channels also drive the followed rig itself: shape keys named after '
                    'ARKit channels on its bound meshes (eyeBlinkLeft, eyeLookUpRight...) '
                    'and its Jaw bone from jawOpen')
    jaw_angle: bpy.props.FloatProperty(
        name='Jaw open angle (deg)', default=30.0, min=0.0, max=90.0,
        description='Rotation of the followed rig Jaw bone at jawOpen = 1')

    def draw(self, context):
        layout = self.layout
        layout.prop(self, 'repo_path')
        layout.prop(self, 'camera')
        layout.prop(self, 'face_camera')
        layout.prop(self, 'disable_face')
        layout.prop(self, 'stable_rig')
        layout.prop(self, 'hide_lost_rig')
        layout.prop(self, 'retarget_mode')
        layout.prop(self, 'spine_smoothing')
        layout.prop(self, 'face_character')
        if self.face_character:
            layout.prop(self, 'jaw_angle')


CLASSES = (RGBMOCAP_OT_BoneStreamConnect, RGBMOCAP_OT_BoneStreamDisconnect,
           RGBMOCAP_OT_BoneStreamClean, RGBMOCAP_OT_BoneStreamNeutral,
           RGBMOCAP_OT_BoneStreamBake,
           RGBMOCAP_OT_OneClickStart, RGBMOCAP_OT_OneClickStop,
           RGBMOCAP_PT_BoneStream, RGBMOCAP_Preferences)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.rgbmocap_bone_stream_port = bpy.props.IntProperty(
        name='Port', default=PORT, min=1024, max=65535, options={'SKIP_SAVE'})
    bpy.types.Scene.rgbmocap_face_object = bpy.props.PointerProperty(
        name='Face Object', type=bpy.types.Object,
        description='Mesh whose ARKit-named shape keys receive the live face',
        poll=lambda self, o: o.type == 'MESH')
    bpy.types.Scene.rgbmocap_autostart = bpy.props.BoolProperty(
        name='Auto-start',
        description='Launch RGB MoCap Live and connect automatically when this file opens',
        default=False)
    bpy.types.Scene.rgbmocap_follow_rig = bpy.props.PointerProperty(
        name='Follow Rig', type=bpy.types.Object,
        description="Character armature driven by the stream rig: bones tagged with "
                    "a 'rgbmocap_link' property follow the stream bone named by its value. "
                    "Unset to auto-detect the tagged armature in this scene",
        poll=lambda self, o: o.type == 'ARMATURE')
    bpy.app.handlers.load_pre.append(before_load)
    bpy.app.handlers.load_post.append(after_load)
    bpy.app.handlers.undo_post.append(after_undo)
    bpy.app.handlers.redo_post.append(after_undo)


def unregister():
    before_load(None)
    if bpy.app.timers.is_registered(launcher_tick):
        bpy.app.timers.unregister(launcher_tick)
    bpy.app.handlers.load_pre.remove(before_load)
    bpy.app.handlers.load_post.remove(after_load)
    bpy.app.handlers.undo_post.remove(after_undo)
    bpy.app.handlers.redo_post.remove(after_undo)
    del bpy.types.WindowManager.rgbmocap_bone_stream_port
    del bpy.types.Scene.rgbmocap_face_object
    del bpy.types.Scene.rgbmocap_autostart
    del bpy.types.Scene.rgbmocap_follow_rig
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
