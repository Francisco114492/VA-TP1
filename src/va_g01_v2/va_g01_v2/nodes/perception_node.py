import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, String
from visualization_msgs.msg import MarkerArray

from va_g01_v2.core.ground import GroundSegmenter
from va_g01_v2.core.obstacles import ObstacleDetector
from va_g01_v2.core.parking import ParkingSpotDetector
from va_g01_v2.core.preprocessor import PointCloudPreprocessor
from va_g01_v2.core.road_boundaries import RoadBoundaryDetector
from va_g01_v2.ros_utils.converter import (
    boundaries_to_marker_array,
    boxes_to_marker_array,
    o3d_to_pc2,
    parking_to_marker_array,
    pc2_to_numpy,
)
from va_g01_v2.ros_utils.tf_publisher import publish_static_tf


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception_node")

        # Parâmetros
        self.declare_parameters(
            "",
            [
                ("frames_per_revolution", 2),
                ("tf_parent_frame", "base_link"),
                ("tf_child_frame", "velodyne"),
                ("tf_x", 1.52),
                ("tf_y", -0.36),
                ("tf_z", 1.425),
                ("tf_roll", 0.0),
                ("tf_pitch", 0.0),
                ("tf_yaw", 0.0),
                ("roi_x_min", -2.0),
                ("roi_x_max", 15.0),
                ("roi_y_min", -8.0),
                ("roi_y_max", 8.0),
                ("roi_z_min", -0.6),
                ("roi_z_max", 2.2),
                ("voxel_size", 0.10),
                ("ground_distance_threshold", 0.12),
                ("ground_num_iterations", 150),
                ("cluster_eps", 0.45),
                ("cluster_min_points", 10),
                ("min_box_height", 0.20),
                ("ego_x_min", -1.0),
                ("ego_x_max", 3.0),
                ("ego_y_min", -1.0),
                ("ego_y_max", 1.2),
                ("ego_z_min", -0.5),
                ("ego_z_max", 2.2),
                ("ground_z_max_candidate", 0.25),
                ("boundary_x_min", 2.0),
                ("boundary_x_max", 12.0),
                ("boundary_max_half_width", 5.5),
                ("boundary_coast_frames", 10),
                ("boundary_default_width", 4.5),
                ("boundary_min_width", 2.2),
                ("boundary_max_width", 8.5),
                ("boundary_block_x_max", 5.5),
                ('enable_parking', False),
                ("parking_slot_width", 2.0),
                ("parking_min_length", 4.5),
                ("parking_min_ground_points", 12),
                ("parking_require_flank", True),
                ("parking_confirm_frames", 2),
            ],
        )

        self.base_frame = self.p("tf_parent_frame")
        self.frames_per_rev = max(1, int(self.p("frames_per_revolution")))
        self._cloud_buffer = []

        # 1. Publicar TF estático
        self._tf_broadcaster = publish_static_tf(
            self,
            self.base_frame,
            self.p("tf_child_frame"),
            self.p("tf_x"),
            self.p("tf_y"),
            self.p("tf_z"),
            self.p("tf_roll"),
            self.p("tf_pitch"),
            self.p("tf_yaw"),
        )

        # 2. Instanciar módulos core
        roi = (
            self.p("roi_x_min"),
            self.p("roi_x_max"),
            self.p("roi_y_min"),
            self.p("roi_y_max"),
            self.p("roi_z_min"),
            self.p("roi_z_max"),
        )
        ego_box = (
            self.p("ego_x_min"),
            self.p("ego_x_max"),
            self.p("ego_y_min"),
            self.p("ego_y_max"),
            self.p("ego_z_min"),
            self.p("ego_z_max"),
        )
        self.preprocessor = PointCloudPreprocessor(
            self.p("tf_x"),
            self.p("tf_y"),
            self.p("tf_z"),
            self.p("tf_roll"),
            self.p("tf_pitch"),
            self.p("tf_yaw"),
            roi_limits=roi,
            voxel_size=self.p("voxel_size"),
            ego_box=ego_box,
        )
        self.ground = GroundSegmenter(
            distance_threshold=self.p("ground_distance_threshold"),
            num_iterations=self.p("ground_num_iterations"),
            z_max_candidate=self.p("ground_z_max_candidate"),
        )
        self.boundaries = RoadBoundaryDetector(
            x_min=self.p("boundary_x_min"),
            x_max=self.p("boundary_x_max"),
            max_half_width=self.p("boundary_max_half_width"),
            max_coast_frames=int(self.p("boundary_coast_frames")),
            default_road_width=self.p("boundary_default_width"),
            min_road_width=self.p("boundary_min_width"),
            max_road_width=self.p("boundary_max_width"),
            block_x_max=self.p("boundary_block_x_max"),
        )
        self.obstacles = ObstacleDetector(
            eps=self.p("cluster_eps"),
            min_points=self.p("cluster_min_points"),
            min_height=self.p("min_box_height"),
        )
        self.enable_parking = bool(self.p('enable_parking'))
        if self.enable_parking:
            self.parking = ParkingSpotDetector(
                x_min=self.p("boundary_x_min"),
                x_max=self.p("boundary_x_max"),
                slot_width=self.p("parking_slot_width"),
                min_slot_length=self.p("parking_min_length"),
                min_ground_points=int(self.p("parking_min_ground_points")),
                require_flanking_obstacle=bool(self.p("parking_require_flank")),
                confirm_frames=int(self.p("parking_confirm_frames")),
            )

        # 3. Subscrição e publicações
        self.sub = self.create_subscription(
            PointCloud2, "/velodyne_points", self._on_cloud, 10
        )
        self.pub_road = self.create_publisher(PointCloud2, "estrada", 10)
        self.pub_obs = self.create_publisher(PointCloud2, "obstaculos", 10)
        self.pub_boxes = self.create_publisher(MarkerArray, "caixas_obstaculos", 10)
        self.pub_full = self.create_publisher(PointCloud2, "velodyne_completo", 10)
        self.pub_state = self.create_publisher(String, "estado", 10)
        self.pub_boundaries = self.create_publisher(MarkerArray, "limites_estrada", 10)
        self.pub_parking = self.create_publisher(MarkerArray, "estacionamento", 10)

        self.get_logger().info(
            f"va_g01_v2 perception_node pronto (frames_per_revolution={self.frames_per_rev})."
        )

    def p(self, name):
        return self.get_parameter(name).value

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
        road_pcd, non_road_pcd, plane_model = self.ground.segment(pcd)
        boxes = self.obstacles.detect(non_road_pcd)
        bounds = self.boundaries.detect(non_road_pcd, plane_model=plane_model)
        if self.enable_parking: 
            spots = self.parking.detect(
                road_pcd, non_road_pcd, bounds, plane_model=plane_model
            )

        stamp = msg.header.stamp

        state_msg = bounds.status_text
        if spots:
            state_msg += f" | ESTACIONAMENTO ({len(spots)})"

        self.pub_road.publish(o3d_to_pc2(road_pcd, stamp, self.base_frame))
        self.pub_obs.publish(o3d_to_pc2(non_road_pcd, stamp, self.base_frame))
        self.pub_boxes.publish(boxes_to_marker_array(boxes, stamp, self.base_frame))
        self.pub_state.publish(String(data=state_msg))
        self.pub_boundaries.publish(
            boundaries_to_marker_array(bounds, stamp, self.base_frame)
        )
        if self.enable_parking:
            self.pub_parking.publish(parking_to_marker_array(spots, stamp, self.base_frame))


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
