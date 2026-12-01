import numpy as np
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point


# RGBA per threat level (visible in Foxglove / RViz)
_THREAT_COLOR = {
    "high":   (1.00, 0.15, 0.15, 0.55),  # red
    "medium": (1.00, 0.55, 0.10, 0.50),  # orange
    "low":    (0.55, 0.55, 0.55, 0.35),  # grey
}


def pc2_to_numpy(msg: PointCloud2) -> np.ndarray:
    pts = point_cloud2.read_points_numpy(
        msg, field_names=("x", "y", "z"), skip_nans=True
    )
    return np.asarray(pts, dtype=np.float64)


def o3d_to_pc2(pcd, stamp, frame_id: str) -> PointCloud2:
    header = Header(stamp=stamp, frame_id=frame_id)
    pts = np.asarray(pcd.points, dtype=np.float32)
    return point_cloud2.create_cloud_xyz32(header, pts)


def _rotation_matrix_to_quaternion(R: np.ndarray):
    """Convert a 3x3 rotation matrix to (x, y, z, w) quaternion."""
    R = np.asarray(R, dtype=np.float64)
    trace = float(R[0, 0] + R[1, 1] + R[2, 2])

    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    return float(x), float(y), float(z), float(w)


def boxes_to_marker_array(boxes, stamp, frame_id: str) -> MarkerArray:
    arr = MarkerArray()

    # Clear previous markers so Foxglove / RViz do not keep stale boxes
    clear = Marker()
    clear.header.stamp = stamp
    clear.header.frame_id = frame_id
    clear.action = Marker.DELETEALL
    arr.markers.append(clear)

    for box in boxes:
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = frame_id
        m.ns = "obstacles"
        m.id = box.id
        m.type = Marker.CUBE
        m.action = Marker.ADD

        m.pose.position.x = float(box.center[0])
        m.pose.position.y = float(box.center[1])
        m.pose.position.z = float(box.center[2])

        # Oriented box → quaternion from rotation matrix
        qx, qy, qz, qw = _rotation_matrix_to_quaternion(box.rotation)
        m.pose.orientation.x = qx
        m.pose.orientation.y = qy
        m.pose.orientation.z = qz
        m.pose.orientation.w = qw

        m.scale.x = float(max(box.extent[0], 0.1))
        m.scale.y = float(max(box.extent[1], 0.1))
        m.scale.z = float(max(box.extent[2], 0.1))

        r, g, b, a = _THREAT_COLOR.get(box.threat, _THREAT_COLOR["low"])
        m.color.r = r
        m.color.g = g
        m.color.b = b
        m.color.a = a

        arr.markers.append(m)

    return arr


def boundaries_to_marker_array(boundaries, stamp, frame_id: str) -> MarkerArray:
    arr = MarkerArray()

    clear = Marker()
    clear.header.stamp = stamp
    clear.header.frame_id = frame_id
    clear.action = Marker.DELETEALL
    arr.markers.append(clear)

    def add_strip(
        pts, ns: str, marker_id: int, rgb, width: float = 0.08, alpha: float = 0.95
    ):
        if len(pts) < 2:
            return
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = frame_id
        m.ns = ns
        m.id = marker_id
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = width
        m.color.r, m.color.g, m.color.b, m.color.a = rgb[0], rgb[1], rgb[2], alpha
        m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts]
        arr.markers.append(m)

    if boundaries.state == "CRUZAMENTO":
        c_left = (0.65, 0.65, 0.65)
        c_right = (0.65, 0.65, 0.65)
        c_center = (0.50, 0.70, 0.85)
        alpha = 0.60
    else:
        c_left = (1.0, 0.45, 0.0) if boundaries.left_estimated else (1.0, 0.85, 0.0)
        c_right = (1.0, 0.45, 0.0) if boundaries.right_estimated else (1.0, 0.85, 0.0)
        c_center = (
            (0.2, 0.9, 0.7)
            if (boundaries.left_estimated or boundaries.right_estimated)
            else (0.1, 1.0, 0.3)
        )
        alpha = 0.95

    add_strip(boundaries.left_points, "road_left", 0, c_left, width=0.10, alpha=alpha)
    add_strip(
        boundaries.right_points, "road_right", 1, c_right, width=0.10, alpha=alpha
    )
    add_strip(
        boundaries.center_points, "road_center", 2, c_center, width=0.07, alpha=alpha
    )

    raw_list = [
        p for p in (boundaries.raw_left_pts, boundaries.raw_right_pts) if len(p) > 0
    ]
    if raw_list:
        raw = np.vstack(raw_list)
        pm = Marker()
        pm.header.stamp = stamp
        pm.header.frame_id = frame_id
        pm.ns = "road_raw_edges"
        pm.id = 3
        pm.type = Marker.POINTS
        pm.action = Marker.ADD
        pm.pose.orientation.w = 1.0
        pm.scale.x = 0.14
        pm.scale.y = 0.14
        pm.color.r, pm.color.g, pm.color.b, pm.color.a = 1.0, 1.0, 1.0, 0.9
        pm.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in raw]
        arr.markers.append(pm)

    return arr


def parking_to_marker_array(spots, stamp, frame_id: str) -> MarkerArray:
    arr = MarkerArray()

    clear = Marker()
    clear.header.stamp = stamp
    clear.header.frame_id = frame_id
    clear.action = Marker.DELETEALL
    arr.markers.append(clear)

    for spot in spots:
        pts = [Point(x=float(c[0]), y=float(c[1]), z=float(c[2])) for c in spot.corners]

        # 1. Contorno do lugar
        outline = Marker()
        outline.header.stamp = stamp
        outline.header.frame_id = frame_id
        outline.ns = "parking_outline"
        outline.id = spot.id
        outline.type = Marker.LINE_STRIP
        outline.action = Marker.ADD
        outline.pose.orientation.w = 1.0
        outline.scale.x = 0.08
        outline.color.r, outline.color.g, outline.color.b, outline.color.a = (
            0.0,
            1.0,
            0.55,
            0.95,
        )
        outline.points = [pts[0], pts[1], pts[2], pts[3], pts[0]]
        arr.markers.append(outline)

        # 2. Área preenchida no chão (2 triângulos)
        fill = Marker()
        fill.header.stamp = stamp
        fill.header.frame_id = frame_id
        fill.ns = "parking_fill"
        fill.id = spot.id
        fill.type = Marker.TRIANGLE_LIST
        fill.action = Marker.ADD
        fill.pose.orientation.w = 1.0
        fill.scale.x = fill.scale.y = fill.scale.z = 1.0
        fill.color.r, fill.color.g, fill.color.b, fill.color.a = 0.0, 0.95, 0.50, 0.25
        fill.points = [pts[0], pts[1], pts[2], pts[0], pts[2], pts[3]]
        arr.markers.append(fill)

        # 3. Etiqueta de texto com o comprimento livre
        label = Marker()
        label.header.stamp = stamp
        label.header.frame_id = frame_id
        label.ns = "parking_label"
        label.id = spot.id
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = float(spot.center[0])
        label.pose.position.y = float(spot.center[1])
        label.pose.position.z = float(spot.center[2] + 0.65)
        label.pose.orientation.w = 1.0
        label.scale.z = 0.45
        label.color.r, label.color.g, label.color.b, label.color.a = 0.9, 1.0, 0.95, 1.0
        label.text = f"ESTAC. ({spot.side}) {spot.length:.1f}m"
        arr.markers.append(label)

    return arr


def _make_clear_marker(stamp, frame_id: str) -> Marker:
    clear = Marker()
    clear.header.stamp = stamp
    clear.header.frame_id = frame_id
    clear.action = Marker.DELETEALL
    return clear


def _build_box_markers(boxes, stamp, frame_id: str) -> list[Marker]:
    markers: list[Marker] = []
    for box in boxes:
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = frame_id
        m.ns = "obstacles"
        m.id = box.id
        m.type = Marker.CUBE
        m.action = Marker.ADD

        m.pose.position.x = float(box.center[0])
        m.pose.position.y = float(box.center[1])
        m.pose.position.z = float(box.center[2])

        qx, qy, qz, qw = _rotation_matrix_to_quaternion(box.rotation)
        m.pose.orientation.x = qx
        m.pose.orientation.y = qy
        m.pose.orientation.z = qz
        m.pose.orientation.w = qw

        m.scale.x = float(max(box.extent[0], 0.1))
        m.scale.y = float(max(box.extent[1], 0.1))
        m.scale.z = float(max(box.extent[2], 0.1))

        r, g, b, a = _THREAT_COLOR.get(box.threat, _THREAT_COLOR["low"])
        m.color.r = r
        m.color.g = g
        m.color.b = b
        m.color.a = a
        markers.append(m)
    return markers


def _build_boundary_markers(boundaries, stamp, frame_id: str) -> list[Marker]:
    markers: list[Marker] = []

    def add_strip(
        pts, ns: str, marker_id: int, rgb, width: float = 0.08, alpha: float = 0.95
    ):
        if len(pts) < 2:
            return
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = frame_id
        m.ns = ns
        m.id = marker_id
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = width
        m.color.r, m.color.g, m.color.b, m.color.a = rgb[0], rgb[1], rgb[2], alpha
        m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts]
        markers.append(m)

    if boundaries.state == "CRUZAMENTO":
        c_left = (0.65, 0.65, 0.65)
        c_right = (0.65, 0.65, 0.65)
        c_center = (0.50, 0.70, 0.85)
        alpha = 0.60
    else:
        c_left = (1.0, 0.45, 0.0) if boundaries.left_estimated else (1.0, 0.85, 0.0)
        c_right = (1.0, 0.45, 0.0) if boundaries.right_estimated else (1.0, 0.85, 0.0)
        c_center = (
            (0.2, 0.9, 0.7)
            if (boundaries.left_estimated or boundaries.right_estimated)
            else (0.1, 1.0, 0.3)
        )
        alpha = 0.95

    add_strip(boundaries.left_points, "road_left", 0, c_left, width=0.10, alpha=alpha)
    add_strip(boundaries.right_points, "road_right", 1, c_right, width=0.10, alpha=alpha)
    add_strip(boundaries.center_points, "road_center", 2, c_center, width=0.07, alpha=alpha)

    raw_list = [
        p for p in (boundaries.raw_left_pts, boundaries.raw_right_pts) if len(p) > 0
    ]
    if raw_list:
        raw = np.vstack(raw_list)
        pm = Marker()
        pm.header.stamp = stamp
        pm.header.frame_id = frame_id
        pm.ns = "road_raw_edges"
        pm.id = 3
        pm.type = Marker.POINTS
        pm.action = Marker.ADD
        pm.pose.orientation.w = 1.0
        pm.scale.x = 0.14
        pm.scale.y = 0.14
        pm.color.r, pm.color.g, pm.color.b, pm.color.a = 1.0, 1.0, 1.0, 0.9
        pm.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in raw]
        markers.append(pm)

    return markers


def boxes_to_marker_array(boxes, stamp, frame_id: str) -> MarkerArray:
    arr = MarkerArray()
    arr.markers.append(_make_clear_marker(stamp, frame_id))
    arr.markers.extend(_build_box_markers(boxes, stamp, frame_id))
    return arr


def boundaries_to_marker_array(boundaries, stamp, frame_id: str) -> MarkerArray:
    arr = MarkerArray()
    arr.markers.append(_make_clear_marker(stamp, frame_id))
    arr.markers.extend(_build_boundary_markers(boundaries, stamp, frame_id))
    return arr


def scene_to_marker_array(boxes, boundaries, stamp, frame_id: str) -> MarkerArray:
    """Publica obstáculos reclassificados e limites da estrada numa única vista."""
    arr = MarkerArray()
    arr.markers.append(_make_clear_marker(stamp, frame_id))
    arr.markers.extend(_build_boundary_markers(boundaries, stamp, frame_id))
    arr.markers.extend(_build_box_markers(boxes, stamp, frame_id))
    return arr