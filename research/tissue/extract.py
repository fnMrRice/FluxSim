"""Extract evaluated, world-space inputs from the reference test without touching its caches."""
import sys
from pathlib import Path

import bpy
import numpy as np


def coordinates(ob, deps):
    state = ob.evaluated_get(deps)
    xyz = np.empty((len(state.data.vertices), 3), dtype=np.float32)
    state.data.vertices.foreach_get("co", xyz.ravel())
    transform = np.asarray(state.matrix_world)
    return (xyz @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def capture(path):
    scene = bpy.context.scene
    if (scene.frame_start, scene.frame_end, scene.render.fps) != (1, 240, 30):
        raise ValueError("Expected the 240-frame Sequence-Tuned scene at 30 fps.")
    objects = [next(o for o in scene.objects if o.name.startswith(f"0{k}  /"))
               for k in (1, 2, 3)]
    body = objects[0]
    soft = next(mod for mod in body.modifiers if mod.type == 'SOFT_BODY')
    if not soft.point_cache.is_baked:
        raise ValueError("A baked reference is required to measure the baseline.")
    triangles = np.array([t.vertices[:] for t in body.data.loop_triangles], dtype=np.int32)
    readings = []
    for name in ("A /", "B /"):
        group = next(g for g in body.vertex_groups if g.name.startswith(name))
        readings.append(next(v.index for v in body.data.vertices
                             if any(w.group == group.index for w in v.groups)))
    rows = []
    for frame in range(1, 241):
        scene.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        rows.append([coordinates(o, deps) for o in objects])
    old = np.array([r[0] for r in rows])
    hands = np.array([r[1:] for r in rows])
    if not (np.isfinite(old).all() and np.isfinite(hands).all()):
        raise ValueError("Non-finite reference data.")
    np.savez(path, old=old, old_hands=hands, ids=readings, triangles=triangles)
    print('Source', old.shape, hands.shape, 'probes', readings, old[0, readings], flush=True)


if __name__ == "__main__":
    if not bpy.app.background:
        raise RuntimeError("Use Blender in background mode.")
    capture(Path(sys.argv[sys.argv.index("--") + 1]))
