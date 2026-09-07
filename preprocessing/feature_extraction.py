"""
Geometry and topology feature extraction utilities for the C3AM DGCNN pipeline.

This module extracts face- and edge-level attributes from STEP geometry using
pythonOCC / OpenCascade. The extracted attributes are later used to construct
an adjacency-attributed graph (AAG).
"""

import math
import numpy as np

from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.GeomLProp import GeomLProp_CLProps, GeomLProp_SLProps
from OCC.Core.GProp import GProp_GProps
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCC.Core.TopAbs import TopAbs_IN, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
    GeomAbs_BSplineSurface,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_Line,
    GeomAbs_Circle,
    GeomAbs_Ellipse,
    GeomAbs_BSplineCurve,
)


# Surface-type encoding used as a face attribute.
SURFACE_TYPE_MAP = {
    GeomAbs_Plane: 1,
    GeomAbs_Cylinder: 2,
    GeomAbs_Cone: 3,
    GeomAbs_Sphere: 4,
    GeomAbs_Torus: 5,
    GeomAbs_BSplineSurface: 6,
    GeomAbs_SurfaceOfRevolution: 7,
    GeomAbs_SurfaceOfExtrusion: 8,
}


# Curve-type encoding used as an edge attribute.
CURVE_TYPE_MAP = {
    GeomAbs_Line: 1,
    GeomAbs_Circle: 2,
    GeomAbs_Ellipse: 3,
    GeomAbs_BSplineCurve: 4,
}


def calculate_dihedral_angle(edge, face1, face2):
    """
    Compute the signed dihedral angle between two adjacent faces.

    Args:
        edge: Shared TopoDS_Edge.
        face1: First TopoDS_Face.
        face2: Second TopoDS_Face.

    Returns:
        float: Signed dihedral angle in radians.
    """
    try:
        surface1 = BRep_Tool.Surface(face1)
        surface2 = BRep_Tool.Surface(face2)

        curve_handle, first, last = BRep_Tool.Curve(edge)
        if curve_handle is None:
            return 0.0

        mid_param = (first + last) / 2.0
        mid_point = curve_handle.Value(mid_param)

        projector1 = GeomAPI_ProjectPointOnSurf(mid_point, surface1)
        if projector1.NbPoints() == 0:
            raise ValueError("Failed to project the edge midpoint onto face 1.")
        u1, v1 = projector1.LowerDistanceParameters()

        projector2 = GeomAPI_ProjectPointOnSurf(mid_point, surface2)
        if projector2.NbPoints() == 0:
            raise ValueError("Failed to project the edge midpoint onto face 2.")
        u2, v2 = projector2.LowerDistanceParameters()

        p1 = gp_Pnt()
        du1 = gp_Vec()
        dv1 = gp_Vec()
        surface1.D1(u1, v1, p1, du1, dv1)
        normal1 = du1.Crossed(dv1)

        p2 = gp_Pnt()
        du2 = gp_Vec()
        dv2 = gp_Vec()
        surface2.D1(u2, v2, p2, du2, dv2)
        normal2 = du2.Crossed(dv2)

        denom = normal1.Magnitude() * normal2.Magnitude()
        if denom <= 1e-12:
            return 0.0

        cosine = normal1.Dot(normal2) / denom
        angle = math.acos(max(min(cosine, 1.0), -1.0))

        cross_product = normal1.Crossed(normal2)
        convexity = 1 if cross_product.Z() > 0 else -1

        return angle * convexity

    except Exception as exc:
        print(f"Dihedral-angle computation failed: {exc}")
        return 0.0


def extract_edge_6d(edge, num_samples=10):
    """
    Sample 6D edge features [X, Y, Z, Tx, Ty, Tz].

    Args:
        edge: TopoDS_Edge.
        num_samples: Number of uniformly sampled curve parameters.

    Returns:
        list: Sampled 6D vectors.
    """
    curve_handle, first, last = BRep_Tool.Curve(edge)

    if curve_handle is None:
        print("Curve handle is unavailable.")
        return []

    u_samples = np.linspace(first, last, num_samples)
    features = []

    props = GeomLProp_CLProps(1, 1e-6)
    props.SetCurve(curve_handle)

    for u in u_samples:
        try:
            point = curve_handle.Value(u)
            props.SetParameter(u)
            tangent = props.D1()

            features.append([
                point.X(),
                point.Y(),
                point.Z(),
                tangent.X(),
                tangent.Y(),
                tangent.Z(),
            ])

        except Exception as exc:
            print(f"Edge sampling failed at u={u}: {exc}")

    return features


def extract_edge_properties(edge, connected_faces):
    """
    Extract curve type, edge length, convexity, and dihedral angle.

    Args:
        edge: TopoDS_Edge.
        connected_faces: OpenCascade face list associated with the edge.

    Returns:
        dict: Edge-property dictionary.
    """
    properties = {
        "E-type": 0,
        "E-len": 0.0,
        "E-conv": 0,
        "E-ang": 0.0,
    }

    try:
        curve_adaptor = BRepAdaptor_Curve(edge)
        curve_type = curve_adaptor.GetType()
        properties["E-type"] = CURVE_TYPE_MAP.get(curve_type, 0)
    except Exception as exc:
        print(f"Curve-type extraction failed: {exc}")

    try:
        props = GProp_GProps()
        brepgprop.LinearProperties(edge, props)
        properties["E-len"] = props.Mass()
    except Exception as exc:
        print(f"Edge-length computation failed: {exc}")

    if connected_faces.Size() == 2:
        face1 = connected_faces.First()
        face2 = connected_faces.Last()

        try:
            dihedral_angle = calculate_dihedral_angle(edge, face1, face2)
            properties["E-ang"] = dihedral_angle
            properties["E-conv"] = 1 if dihedral_angle > 0 else -1
        except Exception as exc:
            print(f"Convexity/dihedral extraction failed: {exc}")

    return properties


def extract_face_features(face, uv_features):
    """
    Extract face-level geometric and topological attributes.

    Args:
        face: TopoDS_Face.
        uv_features: Flattened UV-sampled feature vector.

    Returns:
        dict: Face-feature dictionary.
    """
    features = {
        "uv_features": uv_features,
        "F-type": 0,
        "F-area": 0.0,
        "F-loop": 0,
        "F-adj": 0,
    }

    try:
        surface_adaptor = BRepAdaptor_Surface(face)
        surface_type = surface_adaptor.GetType()
        features["F-type"] = SURFACE_TYPE_MAP.get(surface_type, 0)
    except Exception as exc:
        print(f"Surface-type extraction failed: {exc}")

    try:
        props = GProp_GProps()
        brepgprop.SurfaceProperties(face, props)
        features["F-area"] = props.Mass()
    except Exception as exc:
        print(f"Face-area computation failed: {exc}")

    try:
        wire_explorer = TopExp_Explorer(face, TopAbs_WIRE)
        loop_count = 0

        while wire_explorer.More():
            loop_count += 1
            wire_explorer.Next()

        features["F-loop"] = loop_count

    except Exception as exc:
        print(f"Boundary-loop extraction failed: {exc}")

    return features


def normalize_and_clip_uv(surface, u, v):
    """
    Normalize periodic UV coordinates and clip non-periodic coordinates.

    Args:
        surface: OpenCascade geometric surface handle.
        u: U parameter.
        v: V parameter.

    Returns:
        tuple: Corrected (u, v).
    """
    try:
        u_min, u_max, v_min, v_max = surface.Bounds()
        epsilon = 1e-6

        if u_min == u_max:
            u = u_min
        elif surface.IsUPeriodic():
            u_period = u_max - u_min
            if u_period > 0:
                u = ((u - u_min) % u_period) + u_min
        else:
            u = max(min(u, u_max - epsilon), u_min + epsilon)

        if v_min == v_max:
            v = v_min
        elif surface.IsVPeriodic():
            v_period = v_max - v_min
            if v_period > 0:
                v = ((v - v_min) % v_period) + v_min
        else:
            v = max(min(v, v_max - epsilon), v_min + epsilon)

        return u, v

    except Exception as exc:
        print(f"UV normalization failed: {exc}")
        return 0.0, 0.0


def validate_uv(surface, u, v):
    """
    Validate that UV parameters are within the surface bounds.
    """
    u_min, u_max, v_min, v_max = surface.Bounds()

    if not (u_min <= u <= u_max and v_min <= v <= v_max):
        raise ValueError(
            f"UV parameters are outside the valid range: "
            f"U={u}, V={v}, bounds=({u_min}, {u_max}, {v_min}, {v_max})"
        )


def extract_uv_features(face, u_samples=5, v_samples=5):
    """
    Extract UV-sampled point, normal, and trimming-state features.

    Each valid UV sample contributes:
        [X, Y, Z, Nx, Ny, Nz, is_trimmed]

    Args:
        face: TopoDS_Face.
        u_samples: Number of samples along U.
        v_samples: Number of samples along V.

    Returns:
        np.ndarray: Flattened UV feature array.
    """
    try:
        geom_surface = BRep_Tool.Surface(face)
        surface_adaptor = BRepAdaptor_Surface(face)

        u_min, u_max, v_min, v_max = (
            surface_adaptor.FirstUParameter(),
            surface_adaptor.LastUParameter(),
            surface_adaptor.FirstVParameter(),
            surface_adaptor.LastVParameter(),
        )

        if u_min == u_max:
            u_max += 1e-3
        if v_min == v_max:
            v_max += 1e-3

        if u_min >= u_max or v_min >= v_max:
            print(
                f"Invalid UV bounds: "
                f"U=({u_min}, {u_max}), V=({v_min}, {v_max})"
            )
            return np.array([])

        u_step = (u_max - u_min) / (u_samples + 1)
        v_step = (v_max - v_min) / (v_samples + 1)
        uv_features = []

        tolerance = 1e-4
        classifier = BRepTopAdaptor_FClass2d(face, tolerance)

        for i in range(1, u_samples + 1):
            for j in range(1, v_samples + 1):
                u = u_min + i * u_step
                v = v_min + j * v_step

                try:
                    u, v = normalize_and_clip_uv(geom_surface, u, v)

                    u = max(min(u, u_max), u_min)
                    v = max(min(v, v_max), v_min)

                    uv_point = gp_Pnt2d(u, v)
                    point_state = classifier.Perform(uv_point)
                    is_trimmed = 1 if point_state == TopAbs_IN else 0

                    properties = GeomLProp_SLProps(
                        geom_surface,
                        1,
                        tolerance,
                    )
                    properties.SetParameters(u, v)

                    if not properties.IsNormalDefined():
                        continue

                    point = properties.Value()
                    normal = properties.Normal()

                    uv_features.append([
                        point.X(),
                        point.Y(),
                        point.Z(),
                        normal.X(),
                        normal.Y(),
                        normal.Z(),
                        is_trimmed,
                    ])

                except Exception as exc:
                    print(
                        f"UV processing failed at U={u}, V={v}: {exc}"
                    )

        return np.asarray(uv_features, dtype=np.float32).flatten()

    except Exception as exc:
        print(f"UV feature extraction failed: {exc}")
        return np.array([], dtype=np.float32)
