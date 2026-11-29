import numpy as np
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray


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