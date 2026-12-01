import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from nav_msgs.msg import OccupancyGrid

from va_planeamento.grid import LocalGrid
from va_g01.percecao.preproc import crop_roi, remove_ground_ransac
from va_g01.percecao.obstaculos import cluster_obstacles


class VelodynePercecaoNode(Node):
    def __init__(self):
        super().__init__("velodyne_percecao")

        # Parâmetros configuráveis em config/params.yaml
        self.declare_parameter("frames_por_volta", 2)
        self.declare_parameter("z_min", -2.5)
        self.declare_parameter("z_max", 2.0)
        self.declare_parameter("min_range", 0.5)
        self.declare_parameter("ground_dist_thresh", 0.15)
        self.declare_parameter("ransac_iters", 50)
        self.declare_parameter("max_tilt_deg", 15.0)
        self.declare_parameter("cluster_cell_size", 0.3)
        self.declare_parameter("cluster_min_points", 10)

        self.declare_parameter("tf_parent_frame", "base_link")
        self.declare_parameter("tf_child_frame", "velodyne")
        self.declare_parameter("tf_x", 1.52)
        self.declare_parameter("tf_y", -0.36)
        self.declare_parameter("tf_z", 1.425)
        self.declare_parameter("tf_roll", 0.0)
        self.declare_parameter("tf_pitch", 0.0)
        self.declare_parameter("tf_yaw", 0.0)

        self.frames_por_volta = self.get_parameter("frames_por_volta").value
        self.z_min = self.get_parameter("z_min").value
        self.z_max = self.get_parameter("z_max").value
        self.min_range = self.get_parameter("min_range").value
        self.ground_dist_thresh = self.get_parameter("ground_dist_thresh").value
        self.ransac_iters = self.get_parameter("ransac_iters").value
        self.max_tilt_deg = self.get_parameter("max_tilt_deg").value
        self.cluster_cell_size = self.get_parameter("cluster_cell_size").value
        self.cluster_min_points = self.get_parameter("cluster_min_points").value

        self._tf_broadcaster = StaticTransformBroadcaster(self)
        self._publish_static_tf()

        self._buffer_pontos = []

        self.sub = self.create_subscription(
            PointCloud2,
            "/velodyne_points",
            self._cb_nuvem,
            qos_profile_sensor_data,
        )
        self.pub_grelha = self.create_publisher(OccupancyGrid, "grelha_local", 10)
        self.get_logger().info(
            f"Nó Velodyne iniciado (frames_por_volta={self.frames_por_volta})"
        )
        self.pub_nuvem = self.create_publisher(PointCloud2, "nuvem_360", 10)

    def _cb_nuvem(self, msg: PointCloud2):
        # Extrai (x, y, z) da PointCloud2 para um array NumPy (N, 3)
        pts = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        self._buffer_pontos.append(pts)

        # Só processa quando tiver a volta completa (360°)
        if len(self._buffer_pontos) < self.frames_por_volta:
            return

        cloud_point = np.vstack(self._buffer_pontos)
        self._buffer_pontos.clear()

        roi_points = crop_roi(
            cloud_point,
            z_min=self.z_min,
            z_max=self.z_max,
            min_range=self.min_range,
        )

        # 2. Ground removal via RANSAC
        non_ground, _ = remove_ground_ransac(
            roi_points,
            distance_threshold=self.ground_dist_thresh,
            max_iterations=self.ransac_iters,
            max_tilt_deg=self.max_tilt_deg,
        )

        # 3. Obstacle clustering & isolated noise filtering
        obstacles, clusters = cluster_obstacles(
            non_ground,
            cell_size=self.cluster_cell_size,
            min_points=self.cluster_min_points,
        )

        if self.pub_nuvem.get_subscription_count() > 0:
            header = msg.header
            header.frame_id = "base_link"
            # self.pub_nuvem.publish(pc2.create_cloud_xyz32(header, obstacles))
            self.pub_nuvem.publish(pc2.create_cloud_xyz32(header, cloud_point))

        # 2. Preencher e publicar a grelha local
        grelha = LocalGrid()
        if len(obstacles) > 0:
            grelha.marcar_pontos(obstacles[:, 0], obstacles[:, 1])

        grid_msg = grelha.para_msg(msg.header)
        grid_msg.header.frame_id = "base_link"
        grid_msg.header.stamp = self.get_clock().now().to_msg()
        self.pub_grelha.publish(grid_msg)


def main(args=None):
    rclpy.init(args=args)
    node = VelodynePercecaoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
