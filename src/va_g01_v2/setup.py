from glob import glob
import os
from setuptools import find_packages, setup

package_name = "va_g01_v2"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "perception_node = va_g01_v2.nodes.perception_node:main",
            "calibration_ground = va_g01_v2.nodes.calibration_ground:main",
        ],
    },
)
