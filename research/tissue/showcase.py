"""Blender background export: -P showcase.py -- study.npz <output-folder> --final

Input: the dressed SoftBody-Sequence-Tuned scene; all motion comes from the
world-space samples, not from any of the source modifiers or drivers.
"""

from pathlib import Path
import struct
import sys

import bpy
from mathutils import Vector
import numpy as np


FRAMES, STILL = 240, 184
WIDTH, HEIGHT = 1600, 1000
PHASES = [(1, "Pinch"), (71, "Tap"), (141, "Pull"), (196, "Release")]
FOLDER = Path("FluxSim-Vertices") / "Tissue-Study"


def pc2(path, data):
    """One sample per frame; PC2 contains absolute positions in Blender axes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, data.shape[1], 1., 1., FRAMES))
        np.ascontiguousarray(data, dtype="<f4").tofile(stream)
    if path.stat().st_size != 32 + 4 * data.size:
        raise IOError(f"Incomplete cache: {path}")


def link(group, name, data):
    obj = bpy.data.objects.new(name, data)
    group.objects.link(obj)
    return obj


def collection(scene, name):
    group = bpy.data.collections.new(name)
    scene.collection.children.link(group)
    return group


def panel_mesh(source, name, points):
    # Rebuild the mesh without the old gripper shape keys. Preserve loop order
    # for the gloves' corner colours as well as the suit's point colours.
    me = bpy.data.meshes.new(name)
    me.from_pydata(points.tolist(), [], [tuple(p.vertices) for p in source.polygons])
    me.update()
    for polygon in me.polygons:
        polygon.use_smooth = True
    src = source.color_attributes.active_color
    rgba = np.empty((len(src.data), 4), np.float32)
    src.data.foreach_get("color", rgba.ravel())
    layer = me.color_attributes.new(name="Suit", type="FLOAT_COLOR", domain=src.domain)
    layer.data.foreach_set("color", rgba.ravel())
    me.color_attributes.active_color = layer
    me.update()
    return me


def cache_modifier(obj, filename):
    mod = obj.modifiers.new("Motion / PC2", "MESH_CACHE")
    mod.cache_format = "PC2"
    mod.time_mode = "FRAME"
    mod.play_mode = "SCENE"
    mod.deform_mode = "OVERWRITE"
    mod.frame_start, mod.frame_scale = 1., 1.  # scene frame 1 = file sample 0
    mod.interpolation = "LINEAR"
    for prop, axis in (("forward_axis", 1), ("up_axis", 2)):
        items = mod.bl_rna.properties[prop].enum_items
        setattr(mod, prop, next(item.identifier for item in items if item.value == axis))
    mod.filepath = "//" + filename.as_posix()


def shade(s):
    s.type, s.light, s.studio_light = "SOLID", "STUDIO", "paint.sl"
    s.color_type, s.background_type = "VERTEX", "WORLD"
    s.show_shadows = s.show_object_outline = s.show_specular_highlight = s.show_cavity = False


def rgb(value):
    return tuple(((int(value[i:i + 2], 16) / 255 + .055) / 1.055) ** 2.4 for i in (0, 2, 4))


def stage(scene, camera, scale):
    group = collection(scene, "03  /  Study  +  timeline")
    group.hide_select = True
    dark, paper, muted = "102035", "E9F4FF", "A5BDCF"
    amber, mint = "FFAB68", "61E3CD"
    materials = {}

    def at(obj, x, y, depth):
        obj.parent = camera
        obj.location = ((x - WIDTH / 2) * scale, (HEIGHT / 2 - y) * scale, depth)
        obj.scale = (scale,) * 3
        return obj

    def rect(x, y, w, h, colour, depth=-.86):
        me = bpy.data.meshes.new("Rule")
        me.from_pydata([(0, 0, 0), (0, -h, 0), (w, -h, 0), (w, 0, 0)], [], [(0, 1, 2, 3)])
        me.update()
        attr = me.color_attributes.new(name="Ink", type="FLOAT_COLOR", domain="POINT")
        for point in attr.data:
            point.color = (*rgb(colour), 1.)
        me.color_attributes.active_color = attr
        return at(link(group, "Rule", me), x, y, depth)

    def label(text, x, y, size, colour=paper, align="LEFT"):
        data = bpy.data.curves.new(text, "FONT")
        data.body, data.size, data.align_x, data.align_y = text, size, align, "CENTER"
        if colour not in materials:
            mat = bpy.data.materials.new("Ink / " + colour)
            mat.diffuse_color = (*rgb(colour), 1.)
            materials[colour] = mat
        data.materials.append(materials[colour])
        at(link(group, text, data), x, y, -.55)

    rect(-5, -5, WIDTH + 10, 97, dark, -1.2)
    rect(799, 0, 2, 885, "435B71")
    rect(-5, 884, WIDTH + 10, 125, dark, -1.2)
    for i, (tag, title, subtitle, colour) in enumerate((
        ("A", "Hook + Soft Body", "SURFACE", amber),
        ("B", "Volumetric FEM", "SOLID", mint),
    )):
        x = i * WIDTH / 2
        rect(x + 38, 23, 46, 46, colour)
        label(tag, x + 61, 46, 33, dark, "CENTER")
        label(title, x + 106, 46, 38)
        label(subtitle, x + 758, 46, 21, colour, "RIGHT")
        # Orthographic scale bar measured in the image plane.
        start = x + 40
        label("100 mm", start, 818, 18, muted)
        rect(start, 841, .1 / scale, 2, muted)
        for edge in (start, start + .1 / scale):
            rect(edge, 836, 2, 12, muted)

    label("MOTION", 40, 921, 21, mint)
    label("30 FPS   /   240 F", 40, 962, 19, muted)

    def tx(frame):
        return 245. + 1306. * (frame - 1) / (FRAMES - 1)

    for i, (frame, name) in enumerate(PHASES):
        scene.timeline_markers.new(name, frame=frame)
        left = tx(frame)
        right = tx(PHASES[i + 1][0]) if i + 1 < len(PHASES) else tx(FRAMES)
        label(f"{frame:03}", left, 923, 20, muted)
        label(name.upper(), left + 57, 923, 23)
        rect(left, 956, right - left - 5, 6, ("57758E", "456079")[i % 2])
    marker = rect(0, 947, 6, 24, mint, -.67)
    for frame in (1, FRAMES):
        marker.location.x = (tx(frame) - 3 - WIDTH / 2) * scale
        marker.keyframe_insert(data_path="location", index=0, frame=frame)
    anim = marker.animation_data
    curves = anim.action.layers[0].strips[0].channelbag(anim.action_slot).fcurves
    for curve in curves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"


def assemble(scene, arrays, dest, preview):
    scene.frame_set(1)
    originals = list(scene.objects)
    sources = [next(o.data for o in originals if o.name.startswith(f"0{i}  /")) for i in (1, 2, 3)]
    sleeves = [o for o in originals if o.type == "MESH" and o.data.name.startswith("Lab sleeve")]
    assert len(sleeves) == 2
    old_groups = list(scene.collection.children)
    scene.timeline_markers.clear()
    scene.name = "Tissue  /  Contact Study"
    scene.frame_start, scene.frame_end = 1, FRAMES
    scene.sync_mode = "NONE"
    r = scene.render
    r.engine = "BLENDER_WORKBENCH"
    r.resolution_x, r.resolution_y, r.resolution_percentage = WIDTH, HEIGHT, 100
    r.fps, r.fps_base, r.film_transparent = 30, 1., False
    r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGB"
    scene.display.render_aa = "FXAA"
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
    scene.world.color = rgb("263F57")
    shade(scene.display.shading)
    cam = link(scene.collection, "Study / ortho", bpy.data.cameras.new("Study"))
    cam.data.type, cam.data.ortho_scale, cam.data.passepartout_alpha = "ORTHO", 1.52, 1.
    scale = cam.data.ortho_scale / WIDTH
    eye = Vector((1., .17, .085)).normalized()
    rot = (-eye).to_track_quat("-Z", "Y")
    anchor = Vector((0., -.025, 1.005))
    cam.location, cam.rotation_euler = anchor + eye * 3.4, rot.to_euler()
    scene.camera = cam

    check = {}
    for tag, variant, hands, title, side in (
        ("A", "old", "old_hands", "Hook + Soft Body", -1),
        ("B", "new", "hands", "Volumetric FEM", 1),
    ):
        group = collection(scene, f"{tag}  /  {title}")
        offset = rot @ Vector((side * WIDTH * .25 * scale, 0., 0.))
        for cap in sleeves:
            sleeve = link(group, tag + " / " + cap.data.name, cap.data)
            sleeve.matrix_world = cap.matrix_world.copy()
            sleeve.location += offset
        tracks = (arrays[variant], arrays[hands][:, 0], arrays[hands][:, 1])
        for key, mesh, points in zip(("Suit", "Chest-hand", "Hip-hand"), sources, tracks):
            if points.shape != (FRAMES, len(mesh.vertices), 3) or not np.isfinite(points).all():
                raise ValueError(f"{variant} / {key}: invalid samples {points.shape}")
            name = f"{tag} / {key}"
            obj = link(group, name, panel_mesh(mesh, name, points[STILL - 1 if preview else 0]))
            obj.location = offset
            if not preview:
                shared = key != "Suit" and np.array_equal(arrays["hands"], arrays["old_hands"])
                filename = FOLDER / f"{'Shared' if shared else tag}-{key}.pc2"
                if not shared or tag == "A":
                    pc2(dest.parent / filename, points)
                cache_modifier(obj, filename)
                check[obj.name] = points

    # These are in-memory scene IDs only. No changes are saved to the source file.
    for obj in originals:
        bpy.data.objects.remove(obj, do_unlink=True)
    for group in old_groups:
        bpy.data.collections.remove(group)
    for block in list(bpy.data.texts):
        if block.name.startswith("读我"):
            bpy.data.texts.remove(block)
    note = bpy.data.texts.new("读我 · 体积对照")
    note.write("左右均为离线解算结果。A 为原版 Hook + Soft Body；B 为局部体积 FEM。"
               "逐帧顶点轨迹位于 //FluxSim-Vertices/Tissue-Study/，移动工程时请一起保留。\n"
               "第 47 帧捏起、103 帧轻拍、184 帧外拉、196 帧开始释放。\n"
               "两侧共享手部动作。B 使用分层四面体代理，指腹用分布弹簧、掌面用压板近似。"
               "不是完整双向接触，也不是人体生物力学校准数据。"
               "重新解算请参阅 FluxSim/research/tissue/README.md。")
    stage(scene, cam, scale)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active
            shade(view.shading)
            view.overlay.show_overlays = view.show_gizmo = False
            region = view.region_3d
            region.view_rotation, region.view_location, region.view_distance = rot, anchor, 1.2
            region.view_perspective, region.view_camera_zoom, region.view_camera_offset = "CAMERA", 2., (0, 0)
    scene.frame_set(STILL)
    return check


def verify(scene, tracks):
    worst = 0.
    for frame in range(1, FRAMES+1):
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for name, samples in tracks.items():
            obj = scene.objects[name]
            path = Path(bpy.path.abspath(obj.modifiers[0].filepath))
            assert path.is_file(), path
            points = np.empty(samples.shape[1:], dtype=np.float32)
            obj.evaluated_get(depsgraph).data.vertices.foreach_get("co", points.ravel())
            err = np.max(np.abs(points - samples[frame - 1]))
            if not err < 1.e-6:
                raise ValueError(f"Cache mismatch: {name}, frame {frame}, error {err} m")
            worst = max(worst, err)
    print("PC2_OK", len(tracks), "tracks; max error mm", 1000 * worst, flush=True)
    scene.frame_set(STILL)


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    if not bpy.app.background or len(args) != 3 or args[2] not in ("--preview", "--final"):
        raise ValueError("Use Blender background mode: -- <input.npz> <output-directory> --preview|--final")
    preview = args[2] == "--preview"
    dest = Path(args[1]).resolve() / "Tissue-Study"
    if dest.with_suffix(".blend") == Path(bpy.data.filepath).resolve():
        raise ValueError("Source file must be the original comparison reference.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    prefs = bpy.context.preferences.filepaths
    prefs.save_version, prefs.file_preview_type = 0, "NONE"
    with np.load(args[0], allow_pickle=False) as data:
        arrays = {k: data[k] for k in ("old", "new", "hands", "old_hands")}
    scene = bpy.context.scene
    tracks = assemble(scene, arrays, dest, preview)
    if not preview:
        scene.render.filepath = "//Tissue-Study.png"
        project = str(dest.with_suffix(".blend"))
        bpy.ops.wm.save_as_mainfile(filepath=project, compress=True, relative_remap=False)
        bpy.ops.wm.open_mainfile(filepath=project)
        scene = bpy.context.scene
        verify(scene, tracks)
    r = scene.render
    r.filepath = str(dest.with_suffix(".png"))
    bpy.ops.render.render(write_still=True)
    print("STILL_OK", r.filepath, scene.frame_current, flush=True)
    if preview:
        return
    image = r.image_settings
    if hasattr(image, "media_type"):
        image.media_type = "VIDEO"
    image.file_format = "FFMPEG"
    r.ffmpeg.format, r.ffmpeg.codec, r.ffmpeg.audio_codec = "MPEG4", "H264", "NONE"
    r.ffmpeg.constant_rate_factor, r.ffmpeg.ffmpeg_preset = "HIGH", "GOOD"
    r.filepath = str(dest.with_suffix(".mp4"))
    bpy.ops.render.render(animation=True)
    clip = bpy.data.movieclips.load(r.filepath)
    assert clip.frame_duration == FRAMES and abs(clip.fps - 30) < .01
    print("VIDEO_OK", clip.frame_duration, clip.fps, list(clip.size), flush=True)


if __name__ == "__main__":
    main()
