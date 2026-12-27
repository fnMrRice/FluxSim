"""FluxSim | Blender extension for live cloth and soft surface motion."""
import bpy
from . import settings, ui, runtime, cpu, compute

CLASSES = (settings.FLUXSIM_PG_Settings, settings.FLUXSIM_PG_Playback, *ui.CLASSES)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.fluxsim = bpy.props.PointerProperty(type=settings.FLUXSIM_PG_Settings)
    bpy.types.Scene.fluxsim_play = bpy.props.PointerProperty(type=settings.FLUXSIM_PG_Playback)
    for name, func in runtime.HANDLERS:
        getattr(bpy.app.handlers, name).append(func)


def unregister():
    runtime.cleanup()
    for name, func in runtime.HANDLERS:
        callbacks = getattr(bpy.app.handlers, name)
        if func in callbacks:
            callbacks.remove(func)
    del bpy.types.Scene.fluxsim_play
    del bpy.types.Object.fluxsim
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    compute.release()
    cpu.release()
