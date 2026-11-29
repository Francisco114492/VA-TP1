ARG BASE_IMAGE=ros:jazzy-ros-base
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-c"]

# Instala o driver do Velodyne, ferramentas de gravação/visualização e dependências Python
# Instala o driver do Velodyne, ferramentas de gravação/visualização e dependências Python
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-rosbag2-storage-mcap \
        ros-jazzy-foxglove-bridge \
        ros-jazzy-rviz2 \
        ros-jazzy-velodyne \
        python3-numpy \
        python3-pytest \
    && rm -rf /var/lib/apt/lists/*

# Dependências pip
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir --break-system-packages --ignore-installed psutil \
    && pip3 install --no-cache-dir --break-system-packages open3d-cpu

# Workspace ROS 2: o pacote comum (va_planeamento) e o pacote do grupo (va_g01)
WORKDIR /ws
COPY src/ src/
RUN source /opt/ros/jazzy/setup.bash && colcon build

# Entrypoint: carrega o ROS 2 e o workspace antes de qualquer comando
RUN printf '%s\n' '#!/bin/bash' 'set -e' \
        'source /opt/ros/jazzy/setup.bash' 'source /ws/install/setup.bash' 'exec "$@"' \
        > /entrypoint.sh && chmod +x /entrypoint.sh \
    && echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc \
    && echo 'source /ws/install/setup.bash' >> /root/.bashrc

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]