from glob import glob
from setuptools import find_packages, setup

package_name = "va_g01"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Grupo 01",
    maintainer_email="grupo01@ua.pt",
    description="Grupo 01: driver (simulado) e perceção que publica a grelha local",
    license="MIT",
    entry_points={
        "console_scripts": [
            "fake_scan = va_g01.fake_scan:main",
            "scan_to_grid = va_g01.scan_to_grid:main",
            "velodyne_percecao = va_g01.velodyne_node:main",
        ],
    },
)
