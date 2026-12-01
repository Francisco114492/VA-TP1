import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import MarkerArray
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

from va_g01_v2.core.preprocessor import PointCloudPreprocessor
from va_g01_v2.core.ground import GroundSegmenter
from va_g01_v2.core.obstacles import ObstacleDetector
from va_g01_v2.ros_utils.tf_publisher import publish_static_tf
from va_g01_v2.ros_utils.converter import pc2_to_numpy, o3d_to_pc2, boxes_to_marker_array


class PerceptionNode(Node):
    def __init__(self):
        super().__init__('perception_node')

        # Parâmetros
        self.declare_parameters('', [
            ('frames_per_revolution', 2),
            ('tf_parent_frame', 'base_link'),
            ('tf_child_frame', 'velodyne'),
            ('tf_x', 1.52), ('tf_y', -0.36), ('tf_z', 1.425),
            ('tf_roll', 0.0), ('tf_pitch', 0.0), ('tf_yaw', 0.0),
            ('roi_x_min', -2.0), ('roi_x_max', 15.0),
            ('roi_y_min', -8.0), ('roi_y_max', 8.0),
            ('roi_z_min', -0.6), ('roi_z_max', 2.2),
            ('voxel_size', 0.10),
            ('ground_distance_threshold', 0.12),
            ('ground_num_iterations', 150),
            ('cluster_eps', 0.55),
            ('cluster_min_points', 6),
            ('min_box_height', 0.20),
            # Subdivision of large clusters (walls / dense vegetation)
            ('subdivide_max_xy', 3.0),
            ('subdivide_cell', 2.0),
            # Threat classification thresholds
            ('threat_ignore_height', 0.25),
            ('threat_large_footprint', 8.0),
            ('threat_large_max_xy', 4.0),
            ('threat_high_dist', 15.0),
            ('threat_high_aspect', 2.0),
            ('threat_high_footprint', 2.0),
            ('threat_medium_dist', 20.0),
            ('threat_medium_min_height', 0.70),
            ('threat_min_points_reliable', 8),
            # Longitudinal structures (rails, hedges parallel to X)
            ('long_align_deg', 25.0),
            ('long_min_aspect_xy', 2.5),
            ('ego_x_min', -1.0), ('ego_x_max', 3.0),
            ('ego_y_min', -1.0), ('ego_y_max', 1.2),
            ('ego_z_min', -0.5), ('ego_z_max', 2.2),
        ])

        p = lambda name: self.get_parameter(name).value
        self.base_frame = p('tf_parent_frame')
        self.frames_per_rev = max(1, int(p('frames_per_revolution')))
        self._cloud_buffer = []

        # 1. Publicar TF estático
        self._tf_broadcaster = publish_static_tf(
            self, self.base_frame, p('tf_child_frame'),
            p('tf_x'), p('tf_y'), p('tf_z'),
            p('tf_roll'), p('tf_pitch'), p('tf_yaw'),
        )

        # 2. Instanciar módulos core
        roi = (
            p('roi_x_min'), p('roi_x_max'),
            p('roi_y_min'), p('roi_y_max'),
            p('roi_z_min'), p('roi_z_max'),
        )
        ego_box = (
            p('ego_x_min'), p('ego_x_max'),
            p('ego_y_min'), p('ego_y_max'),
            p('ego_z_min'), p('ego_z_max'),
        )
        self.preprocessor = PointCloudPreprocessor(
            p('tf_x'), p('tf_y'), p('tf_z'),
            p('tf_roll'), p('tf_pitch'), p('tf_yaw'),
            roi_limits=roi,
            voxel_size=p('voxel_size'),
            ego_box=ego_box,
        )
        self.ground = GroundSegmenter(
            distance_threshold=p('ground_distance_threshold'),
            num_iterations=p('ground_num_iterations'),
        )
        self.obstacles = ObstacleDetector(
            eps=p('cluster_eps'),
            min_points=p('cluster_min_points'),
            min_height=p('min_box_height'),
            subdivide_max_xy=p('subdivide_max_xy'),
            subdivide_cell=p('subdivide_cell'),
            ignore_height=p('threat_ignore_height'),
            large_footprint=p('threat_large_footprint'),
            large_max_xy=p('threat_large_max_xy'),
            high_threat_dist=p('threat_high_dist'),
            high_aspect=p('threat_high_aspect'),
            high_footprint=p('threat_high_footprint'),
            medium_threat_dist=p('threat_medium_dist'),
            medium_min_height=p('threat_medium_min_height'),
            min_points_reliable=int(p('threat_min_points_reliable')),
            long_align_deg=p('long_align_deg'),
            long_min_aspect_xy=p('long_min_aspect_xy'),
        )

        # 3. Subscrição e publicações
        self.sub = self.create_subscription(PointCloud2, '/velodyne_points', self._on_cloud, 10)
        self.pub_road = self.create_publisher(PointCloud2, 'estrada', 10)
        self.pub_obs = self.create_publisher(PointCloud2, 'obstaculos', 10)
        self.pub_boxes = self.create_publisher(MarkerArray, 'caixas_obstaculos', 10)
        self.pub_full = self.create_publisher(PointCloud2, 'velodyne_completo', 10)

        self.get_logger().info(
            f'va_g01_v2 perception_node pronto (frames_per_revolution={self.frames_per_rev}).'
        )

    def _on_cloud(self, msg: PointCloud2):
        pts = pc2_to_numpy(msg)
        if pts.size == 0:
            return

        self._cloud_buffer.append(pts)
        if len(self._cloud_buffer) < self.frames_per_rev:
            return

        full_pts = (
            np.vstack(self._cloud_buffer)
            if len(self._cloud_buffer) > 1
            else self._cloud_buffer[0]
        )
        self._cloud_buffer.clear()

        full_header = Header(stamp=msg.header.stamp, frame_id=msg.header.frame_id)
        self.pub_full.publish(
            point_cloud2.create_cloud_xyz32(full_header, full_pts.astype(np.float32))
        )

        pcd = self.preprocessor.process(full_pts)
        road_pcd, non_road_pcd, _ = self.ground.segment(pcd)
        boxes = self.obstacles.detect(non_road_pcd)

        stamp = msg.header.stamp
        self.pub_road.publish(o3d_to_pc2(road_pcd, stamp, self.base_frame))
        self.pub_obs.publish(o3d_to_pc2(non_road_pcd, stamp, self.base_frame))
        self.pub_boxes.publish(boxes_to_marker_array(boxes, stamp, self.base_frame))


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
