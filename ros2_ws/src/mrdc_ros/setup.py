from setuptools import find_packages, setup

setup(
    name="mrdc_ros",
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/mrdc_ros"]),
        ("share/mrdc_ros", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "robot_node = mrdc_ros.robot_node:main",
            "run = mrdc_ros.run:main",
        ]
    },
)
