ARG BASE_IMAGE=ros:jazzy-ros-base
FROM ${BASE_IMAGE}
SHELL ["/bin/bash", "-c"]

# Instala o driver do Velodyne e as ferramentas de gravação
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-rosbag2-storage-mcap \
    ros-jazzy-foxglove-bridge \
    ros-jazzy-rviz2 \
    ros-jazzy-velodyne \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws

# Cria o ponto de entrada que carrega o ambiente ROS 2 automaticamente
RUN printf '%s\n' '#!/bin/bash' 'set -e' \
    'source /opt/ros/jazzy/setup.bash' 'exec "$@"' \
    > /entrypoint.sh && chmod +x /entrypoint.sh \
    && echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
