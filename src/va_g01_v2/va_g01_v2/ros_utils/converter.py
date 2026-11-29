import numpy as np
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point


def pc2_to_numpy(msg: PointCloud2) -> np.ndarray:
    pts = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)
    return np.asarray(pts, dtype=np.float64)


def o3d_to_pc2(pcd, stamp, frame_id: str) -> PointCloud2:
    header = Header(stamp=stamp, frame_id=frame_id)
    pts = np.asarray(pcd.points, dtype=np.float32)
    return point_cloud2.create_cloud_xyz32(header, pts)


def boxes_to_marker_array(boxes, stamp, frame_id: str) -> MarkerArray:
    arr = MarkerArray()

    # Limpa caixas do frame anterior no Foxglove/RViz
    clear = Marker()
    clear.header.stamp = stamp
    clear.header.frame_id = frame_id
    clear.action = Marker.DELETEALL
    arr.markers.append(clear)

    for box in boxes:
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = frame_id
        m.ns = 'obstacles'
        m.id = box.id
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose.position.x = float(box.center[0])
        m.pose.position.y = float(box.center[1])
        m.pose.position.z = float(box.center[2])
        m.pose.orientation.w = 1.0
        m.scale.x = float(max(box.extent[0], 0.1))
        m.scale.y = float(max(box.extent[1], 0.1))
        m.scale.z = float(max(box.extent[2], 0.1))
        m.color.r = 1.0
        m.color.g = 0.25
        m.color.b = 0.25
        m.color.a = 0.45
        arr.markers.append(m)

    return arr

def boundaries_to_marker_array(boundaries, stamp, frame_id: str) -> MarkerArray:
    arr = MarkerArray()

    clear = Marker()
    clear.header.stamp = stamp
    clear.header.frame_id = frame_id
    clear.action = Marker.DELETEALL
    arr.markers.append(clear)

    def add_strip(pts, ns: str, marker_id: int, rgb, width: float = 0.08, alpha: float = 0.95):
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

    if boundaries.state == 'CRUZAMENTO':
        c_left = (0.65, 0.65, 0.65)
        c_right = (0.65, 0.65, 0.65)
        c_center = (0.50, 0.70, 0.85)
        alpha = 0.60
    else:
        c_left = (1.0, 0.45, 0.0) if boundaries.left_estimated else (1.0, 0.85, 0.0)
        c_right = (1.0, 0.45, 0.0) if boundaries.right_estimated else (1.0, 0.85, 0.0)
        c_center = (0.2, 0.9, 0.7) if (boundaries.left_estimated or boundaries.right_estimated) else (0.1, 1.0, 0.3)
        alpha = 0.95

    add_strip(boundaries.left_points, 'road_left', 0, c_left, width=0.10, alpha=alpha)
    add_strip(boundaries.right_points, 'road_right', 1, c_right, width=0.10, alpha=alpha)
    add_strip(boundaries.center_points, 'road_center', 2, c_center, width=0.07, alpha=alpha)

    raw_list = [p for p in (boundaries.raw_left_pts, boundaries.raw_right_pts) if len(p) > 0]
    if raw_list:
        raw = np.vstack(raw_list)
        pm = Marker()
        pm.header.stamp = stamp
        pm.header.frame_id = frame_id
        pm.ns = 'road_raw_edges'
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