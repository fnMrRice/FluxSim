"""FluxSim: shortcuts to Blender's own physics stack. Nothing runs on frame changes."""
import bpy
from . import physics, rounding, ui

CLASSES = (*physics.CLASSES, *rounding.CLASSES, *ui.CLASSES)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
