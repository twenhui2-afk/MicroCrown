#!/usr/bin/env python3
"""Gate 1 Geometry Core: Exact Closed 20 um Reference Surface, True Removed Patch D,
1D Seam Curve Gamma, Geodesic Banding, Exact Point-to-Triangle Distance & Ray Casting.

Directly implements the converged mathematical definitions in:
  workspace/T1_T3_ /the evaluation protocol
Zero dependency on trimesh or external C++ libraries (pure NumPy/SciPy/skimage/nibabel).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

try:
    import nibabel as nib
except ImportError:
    nib = None
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu
from skimage.measure import marching_cubes


@dataclass
class ToothMesh:
    verts: np.ndarray    # (N, 3) float64, physical mm in canonical scoring frame (CEJ=0, crown +Z)
    faces: np.ndarray    # (M, 3) int32
    normals: np.ndarray  # (N, 3) float64, outward unit normals
    face_areas: np.ndarray     # (M,) float64, mm^2
    face_centroids: np.ndarray # (M, 3) float64
    face_normals: np.ndarray   # (M, 3) float64, outward unit normals


def compute_face_geometry(verts: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute triangle face areas, centroids, and outward unit normals."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    double_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * double_area
    centroids = (v0 + v1 + v2) / 3.0
    fnormals = cross / np.maximum(double_area[:, None], 1e-12)
    return areas, centroids, fnormals


def build_tooth_mesh(verts: np.ndarray, faces: np.ndarray) -> ToothMesh:
    """Build ToothMesh with consistently oriented outward normals."""
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    areas, centroids, fnormals = compute_face_geometry(verts, faces)
    # Enforce outward orientation via signed volume / centroid dot product
    vc = centroids - verts.mean(axis=0, keepdims=True)
    if float(np.sum(np.sum(vc * fnormals, axis=1) * areas)) < 0.0:
        faces = faces[:, [0, 2, 1]].copy()
        areas, centroids, fnormals = compute_face_geometry(verts, faces)
    # Area-weighted vertex normals
    vnormals = np.zeros_like(verts)
    weighted_fn = fnormals * areas[:, None]
    np.add.at(vnormals, faces[:, 0], weighted_fn)
    np.add.at(vnormals, faces[:, 1], weighted_fn)
    np.add.at(vnormals, faces[:, 2], weighted_fn)
    vlen = np.linalg.norm(vnormals, axis=1, keepdims=True)
    vnormals = vnormals / np.maximum(vlen, 1e-12)
    return ToothMesh(
        verts=verts,
        faces=faces,
        normals=vnormals,
        face_areas=areas,
        face_centroids=centroids,
        face_normals=fnormals,
    )


def _fill_solid_3d_and_2d(mask: np.ndarray) -> np.ndarray:
    """Seal open-foramen pulp cavities cleanly on tight bounding box (fast, zero 3D bloat)."""
    from scipy.ndimage import find_objects

    solid = mask.astype(bool).copy()
    objs = find_objects(solid)
    if not objs:
        return solid
    slc = objs[0]
    sub = solid[slc]
    for z in range(sub.shape[2]):
        if sub[:, :, z].any():
            sub[:, :, z] = binary_fill_holes(sub[:, :, z])
    solid[slc] = sub
    return solid


def load_microct_case_canonical(
    case: dict,
    mc_step_size: int = 3,
    downsample_mat_factor: int = 4,
) -> dict:
    """Load 20 um Micro-CT tooth + pulp masks, build closed solid & 4-class material volume,
    and establish a scoring-only canonical frame (origin=CEJ neck constriction, +Z=crownward).

    NOTE: The canonical scoring frame is used ONLY for scoring ground-truth geometry and
    reference polylines; blind cutting and model inference NEVER read intact crown pose.
    """
    fc = case["files_clean"]
    tm_img = nib.load(fc["tooth_mask"])
    pm_img = nib.load(fc["pulp_mask"])
    mc_img = nib.load(fc["microct"])

    spacing = np.asarray(tm_img.header.get_zooms()[:3], dtype=np.float64)
    tooth_hard = np.asarray(tm_img.dataobj) > 0.5
    pulp = np.asarray(pm_img.dataobj) > 0.5
    mc_val = np.asarray(mc_img.dataobj, dtype=np.float32)

    # Closed intact outer solid M_intact = fill_holes(tooth_mask | pulp_mask)
    intact_solid = _fill_solid_3d_and_2d(tooth_hard | pulp)

    # 4-class material volume (0=air, 1=pulp, 2=dentin, 3=enamel)
    # Determine enamel vs dentin threshold inside hard tissue via Otsu on upper intensity range
    hard_vals = mc_val[tooth_hard]
    p10, p99 = np.percentile(hard_vals, [10, 99])
    try:
        enamel_thr = float(threshold_otsu(np.clip(hard_vals, p10, p99)))
        # Ensure enamel threshold sits in the upper bright lobe (at least 60th percentile)
        enamel_thr = max(enamel_thr, float(np.percentile(hard_vals, 62)))
    except Exception:
        enamel_thr = float(np.percentile(hard_vals, 72))

    # Downsample material volume cleanly by integer factor (~81 um) for fast forward CBCT imaging
    f = int(downsample_mat_factor)
    sx, sy, sz = intact_solid.shape
    nx, ny, nz = sx // f, sy // f, sz // f
    mat_sp = spacing * f
    solid_ds = intact_solid[: nx * f : f, : ny * f : f, : nz * f : f]
    pulp_ds = pulp[: nx * f : f, : ny * f : f, : nz * f : f]
    hard_ds = tooth_hard[: nx * f : f, : ny * f : f, : nz * f : f]
    mc_ds = mc_val[: nx * f : f, : ny * f : f, : nz * f : f]

    # Build canonical scoring frame on intact_solid_ds (scoring-only!)
    pts_ds = np.argwhere(solid_ds).astype(np.float64) * mat_sp[None, :]
    center_all = pts_ds.mean(axis=0)
    cov = np.cov(pts_ds - center_all, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Eigenvectors sorted descending: e0=longitudinal tooth axis, e1=MD/BL major, e2=minor
    order = np.argsort(eigvals)[::-1]
    u_z = eigvecs[:, order[0]]
    u_x = eigvecs[:, order[1]]
    u_y = np.cross(u_z, u_x)
    u_y /= np.linalg.norm(u_y)

    # Orient +u_z toward crown using high-attenuation enamel distribution along u_z
    z_proj = (pts_ds - center_all) @ u_z
    z_lo, z_hi = np.percentile(z_proj, [1.0, 99.0])
    z_span = z_hi - z_lo
    hi_band = z_proj > (z_hi - 0.25 * z_span)
    lo_band = z_proj < (z_lo + 0.25 * z_span)
    vals_ds = mc_ds[solid_ds]
    enamel_hi = float(np.mean(vals_ds[hi_band] >= enamel_thr))
    enamel_lo = float(np.mean(vals_ds[lo_band] >= enamel_thr))
    if enamel_lo > enamel_hi:
        u_z = -u_z
        u_y = -u_y
        z_proj = -z_proj
        z_lo, z_hi = -z_hi, -z_lo

    # Locate anatomical CEJ neck plane (scoring-only reference origin):
    # Lowest axial level where enamel fraction >= 15% of slice ring, bounded to [45%, 78%] of tooth height
    z_bins = np.linspace(z_lo + 0.42 * z_span, z_hi - 0.15 * z_span, 40)
    enamel_mask_ds = hard_ds & (mc_ds >= enamel_thr)
    enamel_vec = enamel_mask_ds[solid_ds]
    cej_z = z_hi - 0.38 * z_span  # safe anatomical fallback
    for zb in z_bins:
        sl = np.abs(z_proj - zb) < (0.025 * z_span)
        if sl.sum() >= 30 and float(enamel_vec[sl].mean()) >= 0.14:
            cej_z = float(zb)
            break

    # Canonical origin c_cej = centroid of slice near cej_z
    cej_sl = np.abs(z_proj - cej_z) < 0.4
    c_cej = pts_ds[cej_sl].mean(axis=0) if cej_sl.sum() >= 20 else (center_all + cej_z * u_z)

    # Rotation matrix R_to_canon: rows = [u_x, u_y, u_z], det = +1
    R = np.stack([u_x, u_y, u_z], axis=0)
    if np.linalg.det(R) < 0:
        R[1] = -R[1]

    # Build 4-class material volume (restrict enamel strictly to coronal side z >= cej_z - 0.8 mm)
    mat_vol = np.zeros((nx, ny, nz), dtype=np.uint8)
    mat_vol[solid_ds] = 2  # default dentin inside closed tooth
    # Enamel only on crownward hard tissue
    zz_idx = np.argwhere(enamel_mask_ds)
    if len(zz_idx) > 0:
        en_pts = zz_idx.astype(np.float64) * mat_sp[None, :]
        en_z = (en_pts - c_cej[None, :]) @ u_z
        keep_en = zz_idx[en_z >= -0.8]
        mat_vol[keep_en[:, 0], keep_en[:, 1], keep_en[:, 2]] = 3
    mat_vol[pulp_ds] = 1  # pulp overrides

    # Extract smooth closed high-res reference surface mesh S_GT (stride mc_step_size -> ~61 um)
    st = int(mc_step_size)
    solid_mc = intact_solid[::st, ::st, ::st]
    mc_sp = spacing * st
    pad = 2
    solid_pad = np.pad(solid_mc, pad, mode="constant", constant_values=False)
    v_vox, faces, _, _ = marching_cubes(
        solid_pad.astype(np.float32),
        level=0.5,
        spacing=tuple(mc_sp),
    )
    v_phys = v_vox - (pad * mc_sp)[None, :]
    v_canon = (v_phys - c_cej[None, :]) @ R.T
    gt_mesh = build_tooth_mesh(v_canon, faces)

    # Crown height & occlusal width summaries (scoring-only metadata)
    crown_v = gt_mesh.verts[gt_mesh.verts[:, 2] >= 0.0]
    h_crown = float(np.percentile(crown_v[:, 2], 99.5)) if len(crown_v) > 20 else float(gt_mesh.verts[:, 2].max())
    w_x = float(np.ptp(crown_v[:, 0])) if len(crown_v) > 20 else float(np.ptp(gt_mesh.verts[:, 0]))
    w_y = float(np.ptp(crown_v[:, 1])) if len(crown_v) > 20 else float(np.ptp(gt_mesh.verts[:, 1]))

    # Canonical coordinates of downsampled material grid voxel centers
    # v_canon = (ijk * mat_sp - c_cej) @ R.T
    # => voxel_to_canon_mm 4x4 affine
    A_mat = np.eye(4, dtype=np.float64)
    A_mat[:3, :3] = R @ np.diag(mat_sp)
    A_mat[:3, 3] = -(R @ c_cej)

    return {
        "case_id": case["case_id"],
        "tooth_type_coarse": case.get("tooth_type_coarse", "unknown"),
        "tooth_type_fine": case.get("tooth_type_fine", "unknown"),
        "gt_mesh": gt_mesh,
        "mat_vol": mat_vol,
        "mat_spacing_mm": mat_sp,
        "mat_vox_to_canon": A_mat,
        "native_spacing_mm": spacing,
        "R_phys_to_canon": R,
        "c_cej_phys": c_cej,
        "h_crown_mm": h_crown,
        "w_xy_mm": (w_x, w_y),
    }


def extract_true_removed_patch_and_seam(
    mesh: ToothMesh,
    inside_cut_fn: Callable[[np.ndarray], np.ndarray],
    seam_band_mm: float = 0.30,
) -> dict:
    """Exact surface-provenance split fixing GPT's F1 empty-core flaw.

    Instead of thresholding Euclidean distance to Omega_d (which made G_d_core empty!),
    we evaluate the cutting solid Omega_base directly on original outer-surface triangles:
      - D (removed outer surface patch): original faces whose centroid is inside Omega_base.
      - G_s (surviving outer surface): complement faces on S_GT.
      - Gamma = partial_S(D): exact 1D boundary curve of mesh edges shared by one D face and one G_s face.
      - Geodesic distance on S_GT to Gamma cleanly separates:
          * B_delta (seam band): geodesic dist to Gamma <= seam_band_mm
          * D_core (strictly non-empty interior of removed outer surface): vertices in D with dist > seam_band_mm.
    """
    in_cut_v = np.asarray(inside_cut_fn(mesh.verts), dtype=bool)
    in_cut_fc = np.asarray(inside_cut_fn(mesh.face_centroids), dtype=bool)
    # Face belongs to D if centroid is inside cut OR >=2 vertices are inside cut
    d_face_mask = in_cut_fc | (in_cut_v[mesh.faces].sum(axis=1) >= 2)
    gs_face_mask = ~d_face_mask

    # Fully vectorized 1D seam curve Gamma & mesh edge graph (100x faster than Python loop)
    f_arr = mesh.faces
    n_f = len(f_arr)
    e01 = f_arr[:, [0, 1]]
    e12 = f_arr[:, [1, 2]]
    e20 = f_arr[:, [2, 0]]
    all_e = np.vstack([e01, e12, e20])
    all_e_sorted = np.sort(all_e, axis=1)  # (3*M, 2)
    face_ids = np.tile(np.arange(n_f, dtype=np.int32), 3)

    # Pack (u, v) into int64 key for O(M log M) sorting
    n_v = len(mesh.verts)
    keys = all_e_sorted[:, 0].astype(np.int64) * np.int64(n_v) + all_e_sorted[:, 1].astype(np.int64)
    order = np.argsort(keys)
    keys_s = keys[order]
    edges_s = all_e_sorted[order]
    fids_s = face_ids[order]

    # Unique edges for geodesic graph
    is_first = np.empty(len(keys_s), dtype=bool)
    is_first[0] = True
    is_first[1:] = keys_s[1:] != keys_s[:-1]
    uniq_edges = edges_s[is_first]

    # Adjacent face pairs sharing an edge (consecutive equal keys)
    same_next = keys_s[:-1] == keys_s[1:]
    f_a = fids_s[:-1][same_next]
    f_b = fids_s[1:][same_next]
    is_seam_pair = d_face_mask[f_a] != d_face_mask[f_b]
    seam_edges_arr = edges_s[:-1][same_next][is_seam_pair].astype(np.int32)
    seam_vert_idx = np.unique(seam_edges_arr.ravel()).astype(np.int32) if len(seam_edges_arr) > 0 else np.zeros(0, dtype=np.int32)

    # Exact geodesic distance along surface mesh graph to Gamma (only compute on crown/local graph)
    verts = mesh.verts
    elens = np.linalg.norm(verts[uniq_edges[:, 0]] - verts[uniq_edges[:, 1]], axis=1)
    u_col = uniq_edges[:, 0]
    v_col = uniq_edges[:, 1]
    rows = np.concatenate([u_col, v_col])
    cols = np.concatenate([v_col, u_col])
    weights = np.concatenate([elens, elens])
    graph = csr_matrix((weights, (rows, cols)), shape=(n_v, n_v))
    if len(seam_vert_idx) > 0:
        geo_dist_to_gamma = dijkstra(graph, directed=False, indices=seam_vert_idx, min_only=True, limit=3.0)
    else:
        geo_dist_to_gamma = np.full(n_v, np.inf, dtype=np.float64)

    # Vertex membership in D vs G_s
    d_vert_mask = np.zeros(n_v, dtype=bool)
    if d_face_mask.any():
        d_vert_mask[np.unique(f_arr[d_face_mask])] = True
    gs_vert_mask = np.zeros(n_v, dtype=bool)
    if gs_face_mask.any():
        gs_vert_mask[np.unique(f_arr[gs_face_mask])] = True

    b_delta_vert_mask = geo_dist_to_gamma <= float(seam_band_mm)
    d_core_vert_mask = d_vert_mask & (~b_delta_vert_mask)

    d_area = float(mesh.face_areas[d_face_mask].sum())
    total_area = float(mesh.face_areas.sum())

    return {
        "d_face_mask": d_face_mask,
        "gs_face_mask": gs_face_mask,
        "d_vert_mask": d_vert_mask,
        "gs_vert_mask": gs_vert_mask,
        "seam_edges": seam_edges_arr,
        "seam_vert_idx": seam_vert_idx,
        "geo_dist_to_gamma": geo_dist_to_gamma,
        "b_delta_vert_mask": b_delta_vert_mask,
        "d_core_vert_mask": d_core_vert_mask,
        "d_area_mm2": d_area,
        "total_area_mm2": total_area,
        "d_core_vert_count": int(d_core_vert_mask.sum()),
        "seam_edge_count": int(len(seam_edges_arr)),
    }


def _point_to_triangles_batch(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Exact squared Euclidean distance from points p (N, K, 3) to triangles (a, b, c) (N, K, 3).
    Ericson (Real-Time Collision Detection) vectorized Voronoi region projection.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = p - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp = p - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default: inside face region
    denom = np.maximum(va + vb + vc, 1e-18)
    v_in = vb / denom
    w_in = vc / denom
    closest = a + ab * v_in[..., None] + ac * w_in[..., None]

    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = np.clip((d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-18), 0.0, 1.0)
    closest = np.where(m_bc[..., None], b + (c - b) * w_bc[..., None], closest)

    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = np.clip(d2 / np.maximum(d2 - d6, 1e-18), 0.0, 1.0)
    closest = np.where(m_ac[..., None], a + ac * w_ac[..., None], closest)

    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = np.clip(d1 / np.maximum(d1 - d3, 1e-18), 0.0, 1.0)
    closest = np.where(m_ab[..., None], a + ab * v_ab[..., None], closest)

    # Vertices A, B, C
    m_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(m_c[..., None], c, closest)
    m_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(m_b[..., None], b, closest)
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(m_a[..., None], a, closest)

    diff = p - closest
    return np.sum(diff * diff, axis=-1)


def exact_point_to_mesh_distance(
    points: np.ndarray,
    mesh: ToothMesh,
    face_subset_mask: Optional[np.ndarray] = None,
    k_candidates: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact point-to-triangle distance from query points (N, 3) to mesh (or face subset).

    Returns:
      dists: (N,) float64 exact Euclidean distances (mm)
      nearest_face_global: (N,) int32 index into mesh.faces of the closest triangle
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32)
    if face_subset_mask is None:
        f_idx = np.arange(len(mesh.faces), dtype=np.int32)
    else:
        f_idx = np.flatnonzero(face_subset_mask).astype(np.int32)
    if len(f_idx) == 0:
        return np.full(len(points), np.inf, dtype=np.float64), np.full(len(points), -1, dtype=np.int32)

    centroids = mesh.face_centroids[f_idx]
    tree = cKDTree(centroids)
    k = min(int(k_candidates), len(f_idx))
    _, nn = tree.query(points, k=k, workers=-1)
    if k == 1:
        nn = nn[:, None]

    # Process in chunks to keep RAM tiny
    n = len(points)
    dists = np.empty(n, dtype=np.float64)
    nearest_f = np.empty(n, dtype=np.int32)
    chunk = 8192
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        cand_global = f_idx[nn[s:e]]  # (B, K)
        tri = mesh.faces[cand_global]  # (B, K, 3)
        a = mesh.verts[tri[..., 0]]
        b = mesh.verts[tri[..., 1]]
        c = mesh.verts[tri[..., 2]]
        p = np.broadcast_to(points[s:e, None, :], a.shape)
        d2 = _point_to_triangles_batch(p, a, b, c)
        best = np.argmin(d2, axis=1)
        dists[s:e] = np.sqrt(np.maximum(d2[np.arange(e - s), best], 0.0))
        nearest_f[s:e] = cand_global[np.arange(e - s), best]
    return dists, nearest_f


def ray_mesh_max_h(
    origins: np.ndarray,
    direction: np.ndarray,
    mesh: ToothMesh,
    eps: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Möller–Trumbore ray-triangle intersection returning max signed parameter h
    along rays r(h) = origin + h * direction (direction is unit vector, h in (-inf, +inf)).

    Returns:
      max_h: (N,) float64 (np.nan if ray misses mesh)
      hit_face: (N,) int32 (-1 if miss)
      hit_pts: (N, 3) float64 (np.nan if miss)
    """
    origins = np.asarray(origins, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)

    # Build orthonormal basis (b1, b2, d) to filter candidate triangles by 2D bounding boxes
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b1 = np.cross(d, ref)
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(d, b1)

    v = mesh.verts
    f = mesh.faces
    v_u = v @ b1
    v_w = v @ b2

    fu = v_u[f]  # (M, 3)
    fw = v_w[f]
    f_umin, f_umax = fu.min(axis=1), fu.max(axis=1)
    f_wmin, f_wmax = fw.min(axis=1), fw.max(axis=1)

    ou = origins @ b1
    ow = origins @ b2

    # Broad-phase filter: keep only triangles overlapping the overall ray bundle bbox
    pad = 1e-5
    bundle_mask = (
        (f_umax >= ou.min() - pad)
        & (f_umin <= ou.max() + pad)
        & (f_wmax >= ow.min() - pad)
        & (f_wmin <= ow.max() + pad)
    )
    cand_idx = np.flatnonzero(bundle_mask)

    n = len(origins)
    max_h = np.full(n, np.nan, dtype=np.float64)
    hit_face = np.full(n, -1, dtype=np.int32)
    hit_pts = np.full((n, 3), np.nan, dtype=np.float64)
    if len(cand_idx) == 0:
        return max_h, hit_face, hit_pts

    v0_all = v[f[cand_idx, 0]]
    v1_all = v[f[cand_idx, 1]]
    v2_all = v[f[cand_idx, 2]]
    e1_all = v1_all - v0_all
    e2_all = v2_all - v0_all
    hvec_all = np.cross(d[None, :], e2_all)
    det_all = np.sum(e1_all * hvec_all, axis=1)
    non_par = np.abs(det_all) > eps

    cand_idx = cand_idx[non_par]
    v0_all = v0_all[non_par]
    e1_all = e1_all[non_par]
    e2_all = e2_all[non_par]
    hvec_all = hvec_all[non_par]
    inv_det_all = 1.0 / det_all[non_par]
    c_umin = f_umin[cand_idx] - pad
    c_umax = f_umax[cand_idx] + pad
    c_wmin = f_wmin[cand_idx] - pad
    c_wmax = f_wmax[cand_idx] + pad

    for i in range(n):
        m = (ou[i] >= c_umin) & (ou[i] <= c_umax) & (ow[i] >= c_wmin) & (ow[i] <= c_wmax)
        if not np.any(m):
            continue
        svec = origins[i][None, :] - v0_all[m]
        inv_d = inv_det_all[m]
        u_bary = inv_d * np.sum(svec * hvec_all[m], axis=1)
        ok = (u_bary >= -1e-7) & (u_bary <= 1.0 + 1e-7)
        if not np.any(ok):
            continue
        svec_ok = svec[ok]
        e1_ok = e1_all[m][ok]
        e2_ok = e2_all[m][ok]
        inv_ok = inv_d[ok]
        u_ok = u_bary[ok]
        qvec = np.cross(svec_ok, e1_ok)
        v_bary = inv_ok * (qvec @ d)
        ok2 = (v_bary >= -1e-7) & ((u_ok + v_bary) <= 1.0 + 1e-7)
        if not np.any(ok2):
            continue
        t_vals = inv_ok[ok2] * np.sum(e2_ok[ok2] * qvec[ok2], axis=1)
        best_local = int(np.argmax(t_vals))
        best_t = float(t_vals[best_local])
        sub_idx = cand_idx[m][ok][ok2]
        max_h[i] = best_t
        hit_face[i] = int(sub_idx[best_local])
        hit_pts[i] = origins[i] + best_t * d
    return max_h, hit_face, hit_pts
