"""Deterministically pre-split marked or all interior seams on simulation copies."""
import math
import bmesh
import numpy as np

MARK = "flux_tear"
_LIMIT = 250000


def _plan(bm, mark):
    cuts = []
    # Automatic tearing must also validate corners incident only to boundaries.
    degree = {} if mark is not None else dict.fromkeys(bm.verts, 0)
    for edge in bm.edges:
        if edge.is_boundary or (mark is not None and not edge[mark]):
            continue
        if not edge.is_manifold:
            if mark is None:
                raise ValueError("自动撕裂需要流形布料，请先清理游离边和非流形边")
            raise ValueError("请仅在两侧各有一个面的边上标记撕裂线")
        cuts.append(edge)
        for v in edge.verts:
            degree[v] = degree.get(v, 0) + 1
    if not cuts:
        if mark is None:
            raise ValueError("布料没有可撕裂的内部边，请增加细分")
        raise ValueError("请先在布料内部标记撕裂线")

    # Cutting k spokes in a closed fan gives k sectors. At a boundary
    # the fan is already open, so the same cuts yield k+1 sectors.
    repeats = {}
    for v, count in degree.items():
        if not v.is_manifold:
            raise ValueError("撕裂线经过非流形顶点，请先清理布料拓扑")
        if any(not (0. < f.calc_area() < math.inf) for f in v.link_faces):
            raise ValueError("撕裂线附近存在退化面，请先清理网格")
        if any(not (0. < e.calc_length() < math.inf) for e in v.link_edges):
            raise ValueError("撕裂线附近存在重叠顶点，请先合并重叠点")
        copies = count if v.is_boundary else count - 1
        if copies:
            repeats[v.index] = copies
    if any(not any(v.index in repeats for v in e.verts) for e in cuts):
        raise ValueError("请连接至少两条相邻内边，或将撕裂线延伸至边界")
    if len(bm.verts) + sum(repeats.values()) > _LIMIT:
        raise ValueError("撕裂后超过 25 万顶点，请降低细分或减少标记")
    return cuts, repeats


def _label(seq):
    # BMesh copies custom data to each new sector. Layer.new creates a
    # fresh layer even if the input already carries this name.
    field = seq.layers.int.new(".fluxsim_split_id")
    for i, item in enumerate(seq):
        item[field] = i
    return field


def _canonical(seq, field, repeats, original_count):
    """Keep the original prefix; order extra sectors by source and face."""
    sectors = {i: [] for i in repeats}
    for item in seq:
        item.index = i = item[field]
        if i in sectors:
            sectors[i].append(item)
    next_id = original_count
    for i in sorted(sectors):
        pieces = sectors[i]
        if len(pieces) != repeats[i] + 1:
            raise ValueError("撕裂分支拓扑异常，请检查交汇点")
        pieces.sort(key=lambda elem: min(face.index for face in elem.link_faces))
        for piece in pieces[1:]:
            piece.index = next_id
            next_id += 1
    if next_id != len(seq):
        raise ValueError("撕裂后的网格数量异常，请检查标记")
    seq.sort()
    seq.index_update()


def split(mesh, *, all_internal=False):
    """Split a private Mesh copy. Automatic mode gives each face corner a vertex."""
    if (mesh.is_editmode or mesh.is_evaluated or mesh.library or mesh.users > 1
            or mesh.shape_keys):
        raise ValueError("请在独立的求值网格副本上构建撕裂拓扑")
    if not all_internal:
        attr = mesh.attributes.get(MARK)
        if attr is None or attr.domain != 'EDGE' or attr.data_type != 'BOOLEAN':
            raise ValueError("请先在编辑模式标记撕裂线（边属性 flux_tear）")
    if len(mesh.vertices) > _LIMIT or (all_internal and len(mesh.loops) > _LIMIT):
        raise ValueError("布料超过 25 万顶点，请先降低细分")
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        # Adding a custom layer can invalidate cached BMesh element handles.
        vertex_id = _label(bm.verts)
        edge_id = _label(bm.edges)
        mark = None if all_internal else bm.edges.layers.bool.get(MARK)
        if not all_internal and mark is None:
            raise ValueError("请刷新布料的撕裂线标记")
        edges, repeats = _plan(bm, mark)
        duplicated_edges = {e.index: 1 for e in edges}
        # Split changes the normal fans. Preserve existing custom normals
        # in object space, not their encoded coordinates in the old fans.
        normals = None
        if mesh.has_custom_normals:
            normals = np.empty((len(mesh.loops), 3), np.float32)
            mesh.corner_normals.foreach_get("vector", normals.ravel())
        bmesh.ops.split_edges(bm, edges=edges)
        if all_internal and len(bm.verts) != len(mesh.loops):
            raise ValueError("自动撕裂遇到异常面角，请先清理布料拓扑")
        bm.faces.index_update()
        _canonical(bm.verts, vertex_id, repeats, len(mesh.vertices))
        _canonical(bm.edges, edge_id, duplicated_edges, len(mesh.edges))
        mapping = np.fromiter((v[vertex_id] for v in bm.verts), np.int32, len(bm.verts))
        bm.verts.layers.int.remove(vertex_id)
        bm.edges.layers.int.remove(edge_id)
        bm.normal_update()
        bm.to_mesh(mesh)
        if normals is not None:
            mesh.normals_split_custom_set(normals)
        mesh.update()
        return mapping
    finally:
        bm.free()
