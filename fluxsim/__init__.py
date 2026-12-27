"""FluxSim: native physics, volumetric tissue and opt-in contact preview."""
import bpy
from . import cache_ui, live, physics, rounding, skin, tissue, tissue_ui, ui

CLASSES = (*physics.CLASSES, *rounding.CLASSES, *cache_ui.CLASSES, *skin.CLASSES, *live.CLASSES,
           *tissue_ui.CLASSES, *ui.CLASSES)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.fluxsim_skin = bpy.props.PointerProperty(type=skin.FLUXSIM_PG_Tissue)
    skin.sync_visibility()
    bpy.types.PHYSICS_PT_add.append(tissue_ui.draw_skin_button)
    bpy.types.PHYSICS_PT_cloth_cache.append(ui.draw_loop)
    bpy.types.PHYSICS_PT_softbody_cache.append(ui.draw_loop)


def unregister():
    cache_ui.cancel_pending()
    live.stop()
    skin.sync_visibility(unloading=True)
    bpy.types.PHYSICS_PT_softbody_cache.remove(ui.draw_loop)
    bpy.types.PHYSICS_PT_cloth_cache.remove(ui.draw_loop)
    bpy.types.PHYSICS_PT_add.remove(tissue_ui.draw_skin_button)
    del bpy.types.Object.fluxsim_skin
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    tissue.release()
