"""Run in an isolated Blender: blender -b --factory-startup --python-exit-code 1 -P tests/check_collisions.py"""

from pathlib import Path
from types import SimpleNamespace
import importlib.util
import bpy
import numpy as np


path = Path(__file__).resolve().parents[1] / "fluxsim" / "collisions.py"
spec = importlib.util.spec_from_file_location("fluxsim_contacts", path)
contacts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contacts)


def make(collider=None, mode="MESH", floor=False):
    s = SimpleNamespace(margin=.05, floor_enabled=floor, floor_z=.2,
                        collider=collider, collision_mode=mode)
    return contacts.make_contact(s, bpy.context.evaluated_depsgraph_get())


def check(points, expected, contact, free=None, prev=None, mu=0.0):
    x = np.asarray(points, dtype=np.float64)
    mask = np.ones(len(x), dtype=bool) if free is None else np.asarray(free, dtype=bool)
    prev = x.copy() if prev is None else np.asarray(prev, dtype=np.float64)
    original = prev.copy()
    contact.project(x, prev, mask, mu)
    np.testing.assert_array_equal(prev, original)
    np.testing.assert_allclose(x, expected, atol=1e-6)


check([[1, 0, -.25], [0, 0, -1], [1, 2, 3]],
      [[.75, 0, .25], [0, 0, -1], [1, 2, 3]], make(floor=True),
      free=[1, 0, 1], prev=[[0, 0, .25], [0, 0, 0], [1, 1, 0]], mu=.5)
empty = bpy.data.objects.new("ContactEmpty", None)
bpy.context.collection.objects.link(empty)
empty.location = (1, 0, 1)
empty.empty_display_size = .5
empty.scale = (1, -2, 1)
check([[1, 0, 1], [1, 0, 1], [1, .8, 1], [1, 0, .5], [1, 2, 1]],
      [[1, 0, 2.05], [-.05, 0, 1], [1, 1.05, 1], [1, 0, .5], [1, 2, 1]],
      make(empty, "SPHERE"), free=[1, 1, 1, 0, 1],
      prev=[[1, 0, 1], [-1, 0, 1], [1, 1.1, 1], [1, 0, .1], [1, 2, 1]])
cube = bpy.data.objects["Cube"]
cube.scale = (-2, 1, .5)
cube.location = (2, 0, 0)
body = make(cube)
check([[5, 0, 0]], [[5, 0, 0]], body)
assert body._tree is None
check([[.1, 0, 0], [2, 1.02, 0], [2, 0, .3], [2, 0, -.5], [2, 0, .4]],
      [[-.05, 0, 0], [2, 1.05, 0], [2, 0, .55], [2, 0, -.55], [2, 0, .4]],
      body, free=[1, 1, 1, 1, 0])
assert body._tree is not None
check([[2.2, 0, .35]], [[2.1, 0, .55]], body, prev=[[2, 0, .55]], mu=.5)
check([[2, 0, 1]], [[2, 0, 5.25**.5 + .05]], make(cube, "SPHERE"))
cube.location.z += 2
check([[2, 0, .3], [2, 0, 2.3]], [[2, 0, .3], [2, 0, 2.55]], make(cube))
print("CONTACT_OK floor friction pins sphere center mirrored_mesh animated_transform broadphase")
