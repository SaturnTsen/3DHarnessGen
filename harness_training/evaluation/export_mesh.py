"""Export scene geometry, including modifiers and instances, to world coordinates.

Copied from 3DCodePerception reward/blender/export_mesh.py (commit 5967552) so that
validation executability uses the same geometry check as the RL reward.

Run after the generated script:
    blender --background --python response.py --python export_mesh.py -- mesh.npz

Every object of the types that render.py renders is converted to a mesh, which must
have vertices, faces, finite coordinates, and a positive surface area, and at least one
object must pass. An empty META object is skipped: the meshes of a metaball family
belong to its base object. On invalid geometry the reason is printed and Blender exits
with INVALID_GEOMETRY_EXIT_CODE before mesh.npz is written.

Output NPZ: vertices (Nx3 coordinates), faces (Mx3 triangle vertex indices).
"""
import sys
from typing import NoReturn

# Blender provides the runtime module; Pixi only contains its type stubs.
import bpy  # pyright: ignore[reportMissingModuleSource]
import numpy as np
from numpy.typing import NDArray

# Same as GEOMETRY_TYPES in render.py.
GEOMETRY_TYPES = ('MESH', 'CURVE', 'SURFACE', 'FONT', 'META')
# Same as INVALID_GEOMETRY_EXIT_CODE in harness_training/evaluation/executability.py.
INVALID_GEOMETRY_EXIT_CODE = 3


def invalid_geometry(reason: str) -> NoReturn:
    print(f'invalid geometry: {reason}', flush=True)
    sys.exit(INVALID_GEOMETRY_EXIT_CODE)


def surface_area(vertices: NDArray[np.float64], faces: NDArray[np.int64]) -> float:
    triangles = vertices[faces]
    return float(np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1).sum() / 2)


vertices: list[NDArray[np.float64]] = []
faces: list[NDArray[np.int64]] = []
offset = 0
depsgraph = bpy.context.evaluated_depsgraph_get()

for instance in depsgraph.object_instances:
    obj = instance.object
    if obj is None or obj.type not in GEOMETRY_TYPES:
        continue
    mesh = obj.to_mesh()
    mesh.calc_loop_triangles()
    local = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get('co', local)
    indices = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get('vertices', indices)
    obj.to_mesh_clear()
    name = f'object {obj.name!r} ({obj.type})'
    if obj.type == 'META' and len(local) == 0:
        continue
    if len(local) == 0:
        invalid_geometry(f'{name} has no vertices')
    if len(indices) == 0:
        invalid_geometry(f'{name} has {len(local) // 3} vertices but no faces')
    matrix = np.array(instance.matrix_world, dtype=np.float64)
    points = local.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    triangles = indices.reshape(-1, 3)
    if not np.isfinite(points).all():
        invalid_geometry(f'{name} has non-finite coordinates')
    area = surface_area(points, triangles)
    if not np.isfinite(area) or area <= 0:
        invalid_geometry(f'{name} has no positive surface area')
    vertices.append(points)
    faces.append(triangles + offset)
    offset += len(points)

if not vertices:
    invalid_geometry('the scene has no mesh, curve, surface, text, or metaball geometry')
np.savez(sys.argv[sys.argv.index('--') + 1], vertices=np.concatenate(vertices), faces=np.concatenate(faces))
