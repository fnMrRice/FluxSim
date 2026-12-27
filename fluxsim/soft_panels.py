"""Blender's own Soft Body panel tree in the FluxSim 3D View sidebar."""
import bpy
from bl_ui import properties_physics_softbody as native


class _SoftContext:
    """Supply the Properties editor's modifier slot without changing bpy.context."""

    def __init__(self, context):
        self._context = context
        self.object = obj = context.active_object
        self.soft_body = (next((m for m in obj.modifiers if m.type == 'SOFT_BODY'), None)
                          if obj else None)

    def __getattr__(self, name):
        return getattr(self._context, name)


def _draw(panel, method):
    # Blender replaces draw with a dispatcher on the first append/prepend.
    # Capture only Blender's method, even if another extension prepended a hook.
    fn = getattr(panel, method)
    original = next(f for f in getattr(fn, '_draw_funcs', (fn,))
                    if getattr(f, '__globals__', None) is vars(native)
                    and f.__qualname__ == f"{panel.__qualname__}.{method}")

    def draw(self, context):
        ctx = _SoftContext(context)
        if ctx.soft_body:
            # The native cache draw sets the point_cache context pointer on the
            # actual layout; its operators then act on this modifier's cache.
            original(self, ctx)

    return draw


def _sidebar_id(identifier):
    return identifier.replace("PHYSICS_PT_", "FLUXSIM_PT_", 1)


def _panel(source, order):
    @classmethod
    def poll(cls, context):
        return bool(source.poll(_SoftContext(context)))

    name = _sidebar_id(source.bl_rna.identifier)
    props = {
        '__module__': __name__,
        'bl_idname': name,
        'bl_label': source.bl_label,
        'bl_translation_context': source.bl_rna.translation_context,
        'bl_space_type': 'VIEW_3D',
        'bl_region_type': 'UI',
        'bl_category': 'FluxSim',
        'bl_order': order,
        'bl_options': set(getattr(source, 'bl_options', ())),
        'poll': poll,
        'draw': _draw(source, 'draw'),
    }
    if parent := getattr(source, 'bl_parent_id', None):
        props['bl_parent_id'] = _sidebar_id(parent)
    if hasattr(source, 'draw_header'):
        props['draw_header'] = _draw(source, 'draw_header')
    return type(name, (bpy.types.Panel,), props)


CLASSES = tuple(_panel(panel, order) for order, panel in enumerate(native.classes, 1))
