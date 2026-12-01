import numpy as np
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray


# RGBA per threat level (visible in Foxglove / RViz)
_THREAT_COLOR = {
    "high":   (1.00, 0.15, 0.15, 0.55),  # red
    "medium": (1.00, 0.55, 0.10, 0.50),  # orange
    "low":    (0.55, 0.55, 0.55, 0.35),  # grey
}


def pc2_to_numpy(msg: PointCloud2) -> np.ndarray:
    pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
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