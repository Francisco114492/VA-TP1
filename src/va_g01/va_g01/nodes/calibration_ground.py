import argparse
import math
import os
import signal
import subprocess
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker

VLP16_CALIB = "/opt/ros/jazzy/share/velodyne_pointcloud/params/VLP16db.yaml"


def kill_proc(proc: subprocess.Popen | None):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        proc.wait(timeout=3)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def fit_ground_plane(
    points: np.ndarray,
    iters: int = 400,
    thresh: float = 0.04,
    min_h: float = 1.50,
    max_h: float = 1.90,
):
    """RANSAC + SVD restrito a planos horizontais perto de 1.695 m abaixo do sensor."""
    n_pts = len(points)
    if n_pts < 100:
        return None

    best_inliers = None
    best_count = 0
    rng = np.random.default_rng(42)

    for _ in range(iters):
        idx = rng.choice(n_pts, 3, replace=False)
        p0, p1, p2 = points[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal /= norm
        if normal[2] < 0:
            normal = -normal
        if normal[2] < 0.7:
            continue

        h = float(-np.dot(normal, p0))
        if not (min_h <= h <= max_h):
            continue

        dist = np.abs((points - p0) @ normal)
        inliers = dist < thresh
        count = int(np.sum(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 80:
        return None

    pts_in = points[best_inliers]
    centroid = pts_in.mean(axis=0)
    _, _, vh = np.linalg.svd(pts_in - centroid, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal

    height_z = float(-np.dot(normal, centroid))
    return normal, height_z, centroid, pts_in


def make_tf(
    stamp, parent: str, child: str, x, y, z, roll=0.0, pitch=0.0, yaw=0.0
) -> TransformStamped:
    t = TransformStamped()
    t.header.stamp = stamp
    t.header.frame_id = parent
    t.child_frame_id = child
    t.transform.translation.x = float(x)
    t.transform.translation.y = float(y)
    t.transform.translation.z = float(z)

    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)

    t.transform.rotation.w = cr * cp * cy + sr * sp * sy
    t.transform.rotation.x = sr * cp * cy - cr * sp * sy
    t.transform.rotation.y = cr * sp * cy + sr * cp * sy
    t.transform.rotation.z = cr * cp * sy - sr * sp * cy
    return t


class CalibradorOneShot(Node):
    def __init__(self, yaw_deg: float, hold_for_viz: bool, on_captured=None):
        super().__init__("calibrador_chao")
        self.yaw = math.radians(yaw_deg)
        self.hold_for_viz = hold_for_viz
        self.on_captured = on_captured
        self._buffer = []
        self._frozen = None
        self.done = False

        self._tf_broadcaster = StaticTransformBroadcaster(self)
        self.sub = self.create_subscription(
            PointCloud2, "/velodyne_points", self._cb, 10
        )
        self.pub_raw = self.create_publisher(PointCloud2, "/calib/raw_frame", 10)
        self.pub_inliers = self.create_publisher(
            PointCloud2, "/calib/ground_inliers", 10
        )
        self.pub_normal = self.create_publisher(Marker, "/calib/plane_normal", 10)

        self.get_logger().info("A capturar 1 volta completa (2 mensagens)...")

    def _cb(self, msg: PointCloud2):
        pts = point_cloud2.read_points_numpy(
            msg, field_names=("x", "y", "z"), skip_nans=True
        )
        pts = np.asarray(pts, dtype=np.float64)
        if pts.size == 0:
            return

        self._buffer.append(pts)
        if len(self._buffer) < 2:
            return

        full_pts = np.vstack(self._buffer)
        self._buffer.clear()

        r = np.hypot(full_pts[:, 0], full_pts[:, 1])
        roi_pts = full_pts[(r > 1.5) & (r < 10.0)]

        res = fit_ground_plane(roi_pts)
        if res is None:
            self.get_logger().warn(
                "Chão não encontrado entre 1.50 m e 1.90 m; a tentar o frame seguinte..."
            )
            return

        normal, z_est, centroid, inlier_pts = res
        nx, ny, nz = normal
        pitch = float(np.arctan2(-nx, np.hypot(ny, nz)))
        roll = float(np.arctan2(ny, nz))

        # Para logo a subscrição e mata bag + pointcloud
        self.destroy_subscription(self.sub)
        if self.on_captured:
            self.on_captured()

        err_mm = (z_est - 1.695) * 1000.0
        print("\n=== CALIBRAÇÃO (1 VOLTA COMPLETA) ===")
        print(f"tf_roll:  {roll:.5f}   # {np.rad2deg(roll):+.2f} deg")
        print(f"tf_pitch: {pitch:.5f}   # {np.rad2deg(pitch):+.2f} deg")
        print(f"tf_yaw:   {self.yaw:.5f}   # {np.rad2deg(self.yaw):+.2f} deg")
        print(
            f"# z medido: {z_est:.3f} m (real: 1.695 m | erro: {err_mm:+.1f} mm | {len(inlier_pts)} pts)\n"
        )

        if not self.hold_for_viz:
            self.done = True
            return

        frame_id = msg.header.frame_id or "velodyne"
        self._frozen = (frame_id, full_pts, inlier_pts, centroid, normal)

        now = self.get_clock().now().to_msg()
        t_footprint = make_tf(now, "base_footprint", "base_link", 0.0, 0.0, 0.270)
        t_velodyne = make_tf(
            now, "base_link", frame_id, 1.52, -0.36, 1.425, roll, pitch, self.yaw
        )
        self._tf_broadcaster.sendTransform([t_footprint, t_velodyne])

        self.create_timer(1.0, self._republish_frozen)
        self._republish_frozen()
        print(
            "Foxglove pronto em ws://localhost:8765 | Fixed Frame: base_footprint | Ctrl+C para sair."
        )

    def _republish_frozen(self):
        frame_id, full_pts, inlier_pts, centroid, normal = self._frozen
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id=frame_id)

        self.pub_raw.publish(
            point_cloud2.create_cloud_xyz32(header, full_pts.astype(np.float32))
        )
        self.pub_inliers.publish(
            point_cloud2.create_cloud_xyz32(header, inlier_pts.astype(np.float32))
        )

        m = Marker()
        m.header = header
        m.ns = "ground_normal"
        m.id = 0
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = 0.05, 0.10, 0.15
        m.color.g, m.color.a = 1.0, 1.0
        m.points = [
            Point(x=float(centroid[0]), y=float(centroid[1]), z=float(centroid[2])),
            Point(
                x=float(centroid[0] + normal[0]),
                y=float(centroid[1] + normal[1]),
                z=float(centroid[2] + normal[2]),
            ),
        ]
        self.pub_normal.publish(m)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bag",
        required=True,
        help="Caminho para o bag (ex.: /data/g01_resultados_...)",
    )
    parser.add_argument(
        "--yaw", type=float, default=0.0, help="Yaw em graus para testar alinhamento"
    )
    parser.add_argument(
        "--foxglove", action="store_true", help="Abre Foxglove bridge e congela o frame"
    )
    args, ros_args = parser.parse_known_args()

    procs = {}
    devnull = subprocess.DEVNULL

    def stop_sources():
        kill_proc(procs.pop("bag", None))
        kill_proc(procs.pop("pc", None))

    try:
        # 1. Arranca velodyne_transform_node para descodificar os packets
        procs["pc"] = subprocess.Popen(
            [
                "ros2",
                "run",
                "velodyne_pointcloud",
                "velodyne_transform_node",
                "--ros-args",
                "-p",
                "model:=VLP16",
                "-p",
                f"calibration:={VLP16_CALIB}",
            ],
            stdout=devnull,
            stderr=devnull,
            start_new_session=True,
        )
        if args.foxglove:
            procs["foxglove"] = subprocess.Popen(
                [
                    "ros2",
                    "launch",
                    "foxglove_bridge",
                    "foxglove_bridge_launch.xml",
                    "port:=8765",
                ],
                stdout=devnull,
                stderr=devnull,
                start_new_session=True,
            )

        time.sleep(1.0)

        # 2. Arranca o bag só para os packets do velodyne
        procs["bag"] = subprocess.Popen(
            [
                "ros2",
                "bag",
                "play",
                args.bag,
                "--loop",
                "--topics",
                "/velodyne_packets",
            ],
            stdout=devnull,
            stderr=devnull,
            start_new_session=True,
        )

        rclpy.init(args=ros_args)
        node = CalibradorOneShot(
            yaw_deg=args.yaw,
            hold_for_viz=args.foxglove,
            on_captured=stop_sources,
        )
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)

        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    except KeyboardInterrupt:
        pass
    finally:
        for p in list(procs.values()):
            kill_proc(p)


if __name__ == "__main__":
    main()
