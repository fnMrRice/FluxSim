"""blender -b --factory-startup --python-exit-code 1 -P tests/check_tear_mesh.py"""
from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fluxsim'))
import tear_mesh
sys.path.pop(0)


def edge_key(e):
    return tuple(sorted(e.vertices))


def grid(lines, *, marker='BOOLEAN'):
    m = bpy.data.meshes.new('TearTest')
    xyz = [(i, j, .02*i*j) for j in range(5) for i in range(5)]
    faces = [(k, k+1, k+6, k+5) for k in range(20) if k%5 < 4]
    m.from_pydata(xyz, [], faces)
    if marker:
        mark = m.attributes.new(tear_mesh.MARK, marker, 'EDGE')
        for e in m.edges:
            mark.data[e.index].value = edge_key(e) in lines
    m.update()
    return m


def decorate(m):
    for name in ('Blue', 'Gold'):
        m.materials.append(bpy.data.materials.new(name))
    for i, f in enumerate(m.polygons):
        f.material_index = i%2
        f.use_smooth = True
    for edge in m.edges:
        edge.use_seam = edge_key(edge) == (6, 11)
    uv = m.uv_layers.new(name='Fabric')
    for i, item in enumerate(uv.uv):
        item.vector = (i/64., i%3)
    for name, domain in (('.fluxsim_split_id', 'POINT'), ('EdgeID', 'EDGE'),
                         ('FaceID', 'FACE'), ('LoopID', 'CORNER')):
        attr = m.attributes.new(name, 'INT', domain)
        for i, val in enumerate(attr.data):
            val.value = i + 100
    m.normals_split_custom_set([(0., .2, .98)] * len(m.loops))
    m.update()


def components(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        faces = set(bm.faces)
        count = 0
        while faces:
            queue = [faces.pop()]
            count += 1
            while queue:
                f = queue.pop()
                for e in f.edges:
                    for other in e.link_faces:
                        if other in faces:
                            queue.append(other)
                            faces.remove(other)
        return count
    finally:
        bm.free()


def snapshot(mesh):
    return ([tuple(v.co) for v in mesh.vertices], [tuple(e.vertices) for e in mesh.edges],
            [tuple(f.vertices) for f in mesh.polygons],
            [tuple(t.vertices) for t in mesh.loop_triangles])


def check_attributes(m, src, ids):
    assert not m.validate(verbose=True, clean_customdata=False)
    assert list(m.materials) == list(src.materials)
    assert [f.material_index for f in m.polygons] == [f.material_index for f in src.polygons]
    assert all(f.use_smooth for f in m.polygons)
    assert len(m.loops) == len(src.loops)
    np.testing.assert_array_equal([u.vector[:] for u in m.uv_layers['Fabric'].uv],
                                  [u.vector[:] for u in src.uv_layers['Fabric'].uv])
    assert m.has_custom_normals
    np.testing.assert_allclose([n.vector[:] for n in m.corner_normals],
                               [n.vector[:] for n in src.corner_normals], atol=3.e-4)
    assert [a.value for a in m.attributes['.fluxsim_split_id'].data] == (ids + 100).tolist()
    assert not m.attributes.get('.fluxsim_split_id.001')
    for name in ('LoopID', 'FaceID'):
        assert [a.value for a in m.attributes[name].data] == [a.value for a in src.attributes[name].data]
    for e in m.edges:
        original = m.attributes['EdgeID'].data[e.index].value - 100
        assert tuple(sorted(ids[list(e.vertices)])) == edge_key(src.edges[original])
        assert e.use_seam == src.edges[original].use_seam
    np.testing.assert_array_equal([v.co[:] for v in m.vertices],
                                  [src.vertices[i].co[:] for i in ids])


def check(lines, copies, islands, *, automatic=False, marker='BOOLEAN'):
    src = grid(lines, marker=marker)
    decorate(src)
    frozen = snapshot(src)
    expected = None
    for _ in range(3):
        m = src.copy()
        try:
            ids = tear_mesh.split(m, all_internal=True) if automatic else tear_mesh.split(m)
            assert ids.dtype == np.int32 and ids.flags.c_contiguous
            np.testing.assert_array_equal(ids, [*range(25), *copies])
            assert components(m) == islands
            check_attributes(m, src, ids)
            if automatic:
                # One unique output ID per corner; each source's first face
                # keeps that source ID. Later faces receive ascending new IDs.
                assert len(m.vertices) == len(m.edges) == len(src.loops)
                corners = [loop.vertex_index for loop in m.loops]
                assert sorted(corners) == list(range(len(src.loops)))
                np.testing.assert_array_equal(ids[corners], [l.vertex_index for l in src.loops])
                for i in range(len(src.vertices)):
                    assert [j for j in corners if ids[j] == i] == np.flatnonzero(ids == i).tolist()
                assert (m.attributes.get(tear_mesh.MARK) is None) == (marker is None)
            topology = snapshot(m)
            if expected is not None:
                assert expected == topology
            expected = topology
        finally:
            bpy.data.meshes.remove(m)
    assert snapshot(src) == frozen
    mats = list(src.materials)
    bpy.data.meshes.remove(src)
    for mat in mats:
        bpy.data.materials.remove(mat)


def reject(mesh, *, automatic=False):
    frozen = snapshot(mesh)
    try:
        tear_mesh.split(mesh, all_internal=automatic)
    except ValueError:
        assert snapshot(mesh) == frozen
    else:
        raise AssertionError('Invalid tear mesh accepted')
    finally:
        bpy.data.meshes.remove(mesh)


def main():
    counts = (len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.objects))
    vertical = {(2, 7), (7, 12), (12, 17), (17, 22)}
    left = {(10, 11), (11, 12)}
    right = {(12, 13), (13, 14)}
    check(vertical, [2, 7, 12, 17, 22], 2)
    check(vertical | {(0, 1)}, [2, 7, 12, 17, 22], 2)
    check({(7, 12), (12, 17)}, [12], 1)
    check({(2, 7)}, [2], 1)
    check(vertical | right, [2, 7, 12, 12, 13, 14, 17, 22], 3)
    check(vertical | left | right, [2, 7, 10, 11, 12, 12, 12, 13, 14, 17, 22], 4)
    # Grid corners belong to one face each, sides to two, interiors to four.
    extras = [i for i in range(25) for _ in range(
        (1 if i%5 in (0, 4) else 2) * (1 if i//5 in (0, 4) else 2) - 1)]
    for marker in (None, 'BOOLEAN', 'INT'):
        check(vertical, extras, 16, automatic=True, marker=marker)
    reject(grid(vertical, marker=None))
    reject(grid(vertical, marker='INT'))
    reject(grid(set()))
    reject(grid({(0, 1)}))
    reject(grid({(7, 12)}))
    bad = grid(vertical)
    bad.vertices[7].co = bad.vertices[12].co
    reject(bad)
    degenerate = grid(set(), marker=None)
    degenerate.vertices[0].co = degenerate.vertices[1].co
    reject(degenerate, automatic=True)
    shared = bpy.data.meshes.new('NonManifold')
    shared.from_pydata([(0,0,0), (1,0,0), (0,1,0), (0,-1,0), (0,0,1)], [],
                       [(0,1,2), (1,0,3), (0,1,4)])
    shared.update()
    reject(shared, automatic=True)
    initial_limit = tear_mesh._LIMIT
    try:
        tear_mesh._LIMIT = 29
        reject(grid(vertical))
        reject(grid(set(), marker=None), automatic=True)
    finally:
        tear_mesh._LIMIT = initial_limit
    assert counts == (len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.objects))
    print('TEAR_MESH_OK seams=6 automatic=3 repeats=3 rejects=10 UV materials normals attributes originals')


if __name__ == '__main__':
    main()
