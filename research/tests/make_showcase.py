"""Rebuild the self-contained demo: blender -b --factory-startup --python-exit-code 1 -P tests/make_showcase.py"""

from math import cos, sin, tau
from pathlib import Path
import sys

import bpy
from mathutils import Vector

if not bpy.app.background or bpy.data.filepath or "--factory-startup" not in sys.argv:
    raise RuntimeError("Use an empty background process with --factory-startup")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fluxsim
from fluxsim import demos, runtime


def collection(scene, name):
    c = bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


def lathe(group, name, x, rings, materials):
    """Profile rows: radius, world height, material of the band immediately below."""
    n = 128
    verts, faces, slots = [], [tuple(reversed(range(n)))], [0]
    for i, (r, z, slot) in enumerate(rings):
        for j in range(n):
            a = tau * j / n
            verts.append((r * cos(a), r * sin(a), z))
            if i:
                p = (i - 1) * n + j
                q = (i - 1) * n + (j + 1) % n
                faces.append((p, q, q + n, p + n))
                slots.append(slot)
    faces.append(tuple(range(len(verts) - n, len(verts))))
    slots.append(rings[-1][2])
    o = demos._mesh(group, name, (x, 0, 0), verts, faces, materials, slots)
    o.data.polygons[0].use_smooth = o.data.polygons[-1].use_smooth = False
    return o


def stage(scene, single=False):
    group = collection(scene, "04 · 展台")
    floor = demos._material("深岩", (.048, .068, .097), .82)
    slate = demos._material("石墨", (.112, .145, .19), .34, .16)
    bronze = demos._material("香槟铜", (.72, .41, .175), .28, .73)
    porcelain = demos._material("雾瓷", (.49, .53, .56), .42)
    demos._mesh(group, "无缝地台", (0, 0, -.235),
                [(-64, -64, 0), (64, -64, 0), (64, 64, 0), (-64, 64, 0)],
                [(0, 1, 2, 3)], [floor])
    rings = [(1.615, -.235, 0), (1.65, -.228, 0), (1.675, -.20, 0),
             (1.675, -.163, 0), (1.685, -.159, 1), (1.685, -.133, 1),
             (1.675, -.129, 1), (1.675, -.106, 0), (1.691, -.101, 2),
             (1.707, -.086, 2), (1.71, -.066, 2), (1.71, -.025, 2),
             (1.699, .001, 2), (1.675, .015, 2), (1.647, .018, 2)]
    for i, x in enumerate((0.,) if single else (-3.7, 0, 3.7), 1):
        lathe(group, f"雾瓷台 · {i:02d}", x, rings, [slate, bronze, porcelain])
    if single:
        group.hide_select = True
        return
    lathe(group, "球托", -3.7, [(.25, .018, 0), (.25, .048, 0), (.23, .066, 1)],
          [slate, bronze])
    lathe(group, "裙撑", 0, [(.34, .018, 0), (.34, .041, 0), (.318, .057, 1),
                            (.11, .058, 1), (.073, .081, 1), (.053, .16, 1),
                            (.045, 1.23, 1)], [slate, bronze])
    group.hide_select = True


def setup_camera(scene):
    group = collection(scene, "05 · 影棚")
    target = Vector((0, 0, 1.0))
    data = bpy.data.cameras.new("全景 · 正交")
    data.type = 'ORTHO'
    data.ortho_scale = 12.25
    data.show_passepartout = False
    camera = bpy.data.objects.new("相机 · 三组演示", data)
    group.objects.link(camera)
    camera.location = target + Vector((1.55, -18, 5.6))
    camera.rotation_euler = (target - camera.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = 1920, 864
    scene.render.resolution_percentage = 100
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    world = scene.world or bpy.data.worlds.new("影棚 · 环境光")
    world.name = "影棚 · 环境光"
    if not world.node_tree:
        world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == 'BACKGROUND')
    bg.inputs['Color'].default_value = (.24, .30, .42, 1)
    bg.inputs['Strength'].default_value = .32
    scene.world = world

    def softbox(name, loc, watts, size, color):
        light = bpy.data.lights.new(name, 'AREA')
        light.shape = 'RECTANGLE'
        light.energy, light.size, light.size_y, light.color = watts, *size, color
        obj = bpy.data.objects.new(name, light)
        group.objects.link(obj)
        obj.location = loc
        obj.rotation_euler = (target - obj.location).to_track_quat('-Z', 'Y').to_euler()

    softbox("主光 · 左前", (-4.8, -5, 8.1), 1420, (6.5, 5), (1, .88, .76))
    softbox("柔光 · 右前", (5.4, -3.6, 5.2), 775, (5, 4.5), (.72, .85, 1))
    softbox("轮廓 · 顶后", (0, 3.4, 5.7), 1220, (10.5, 2), (1, .94, .86))


def viewport(ctx):
    for area in ctx.screen.areas:
        if area.type != 'VIEW_3D':
            continue
        space = area.spaces.active
        shade = space.shading
        shade.type, shade.light, shade.color_type = 'SOLID', 'STUDIO', 'MATERIAL'
        shade.studio_light = 'studio.sl'
        shade.show_specular_highlight = True
        shade.show_shadows, shade.shadow_intensity = True, .29
        shade.show_cavity, shade.cavity_type = True, 'BOTH'
        shade.cavity_ridge_factor, shade.cavity_valley_factor = .42, .83
        shade.curvature_ridge_factor, shade.curvature_valley_factor = .51, .68
        shade.show_object_outline = False
        for field in ('floor', 'ortho_grid', 'axis_x', 'axis_y', 'axis_z', 'text',
                      'cursor', 'extras', 'relationship_lines', 'outline_selected',
                      'camera_guides', 'camera_passepartout'):
            setattr(space.overlay, 'show_' + field, False)
        rv = space.region_3d
        rv.view_location = (0, 0, 1.0)
        rv.view_rotation = ctx.scene.camera.rotation_euler.to_quaternion()
        rv.view_distance = 8.55
        rv.view_perspective = 'CAMERA'
        rv.view_camera_zoom = 27
        rv.view_camera_offset = (0, 0)


def bake_demo(ctx, kind, name, offset):
    # Set offsets before creating any keyframes, including those on the armature.
    ctx.scene.cursor.location = offset
    src = demos.create_demo(ctx, kind)
    group = src.users_collection[0]
    group.name = name
    src.name = name + " · 原件"
    src.fluxsim.backend = 'CPU'
    result, = runtime.bake(ctx, [src])
    group.objects.link(result)
    ctx.scene.collection.objects.unlink(result)
    result.name = name + " · 烘焙"
    result.hide_render = False
    src.hide_set(True)
    src.hide_render = True
    if kind == 'FOLLOW':
        rig = src.modifiers[0].object
        rig.hide_set(True)
        rig.hide_render = True
    # Presentation-only finishing modifiers leave all source topology untouched.
    smooth = result.modifiers.new("平滑表面", 'SUBSURF')
    smooth.levels, smooth.render_levels = 1, 2
    if kind != 'SKIN':
        hem = result.modifiers.new("织物厚度", 'SOLIDIFY')
        hem.thickness, hem.offset = .008, 0.
        hem.material_offset_rim = 1
        for material in result.data.materials:
            shader = next(n for n in material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
            shader.inputs["Sheen Weight"].default_value = .18
    print(f"SHOWCASE {kind} keys={len(result.data.shape_keys.key_blocks)}")
    return result


def main():
    # Clear only the transient factory scene, without reloading user preferences.
    for obj in tuple(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for default in tuple(bpy.context.scene.collection.children):
        bpy.data.collections.remove(default)
    fluxsim.register()
    ctx = bpy.context
    scene = ctx.scene
    scene.name = "FluxSim · 动态材质"
    scene.render.fps = 24
    scene.frame_start = scene.fluxsim_play.bake_start = 1
    scene.frame_end = scene.fluxsim_play.bake_end = 65
    scene.fluxsim_play.sync = True
    scene.frame_set(1)
    tear = '--tear' in sys.argv
    single = '--pair' in sys.argv or tear
    if tear:
        from fluxsim.tear_demo import create_demo
        scene.cursor.location = (0,3,0)
        src = create_demo(ctx)
        active, = runtime.bake(ctx,[src])
        src.hide_set(True)
        src.hide_render = True
        active.hide_render = False
        active.modifiers.new("织物厚度",'SOLIDIFY').thickness = .009
    elif single:
        from fluxsim.interaction_demo import create_interaction
        scene.cursor.location = (0, -3.5, 0)
        sources = create_interaction(ctx)
        outputs = runtime.bake(ctx, sources)
        for src, dst in zip(sources, outputs):
            dst.hide_render = False
            src.hide_set(True)
            src.hide_render = True
            sub = dst.modifiers.new('平滑表面', 'SUBSURF')
            sub.levels = 1
            sub.render_levels = 2
        active = outputs[0]
        active.modifiers.new('织物厚度', 'SOLIDIFY').thickness = .008
    else:
        bake_demo(ctx, 'CLOTH', "01 · 双边方巾", (-.7, 0, 0))
        active = bake_demo(ctx, 'FOLLOW', "02 · 裙摆跟随", (0, 3.45, 0))
        bake_demo(ctx, 'SKIN', "03 · 弹性软垫", (.7, 0, 0))
    scene.cursor.location = (0, 0, 0)
    stage(scene,single)
    setup_camera(scene)
    if single:
        scene.camera.data.ortho_scale = 4.65
        scene.render.resolution_y = 1200
        scene.camera.location.z -= .23
    if tear:
        scene.camera.location = (.95, -16., 3.1)
        scene.camera.rotation_euler = (Vector((0.,0.,1.35)) - scene.camera.location).to_track_quat('-Z','Y').to_euler()
        scene.camera.data.ortho_scale = 4.9
    scene.frame_set(20 if tear else (32 if single else 27))
    viewport(ctx)
    for other in ctx.selected_objects:
        other.select_set(False)
    active.select_set(True)
    ctx.view_layer.objects.active = active
    ctx.view_layer.update()
    ctx.preferences.filepaths.save_version = 0
    ctx.preferences.filepaths.file_preview_type = 'NONE'
    (ROOT / 'releases').mkdir(exist_ok=True)
    stem = "Tear" if tear else ("Contact" if single else "Demo")
    filename = str(ROOT / 'releases' / f"FluxSim-{stem}.blend")
    if bpy.ops.wm.save_as_mainfile(filepath=filename, compress=True) != {'FINISHED'}:
        raise RuntimeError("Could not save " + filename)
    print(f"SAVED {filename}")


if __name__ == '__main__':
    main()
