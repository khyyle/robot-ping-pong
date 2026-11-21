from setuptools import find_packages, setup
from glob import glob

package_name = 'pingpong'

# create a mapping of other files to be copied into the src->install build
# this list is of format: [(<install folder>, <files to place therein>)]
other_files = [
    ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ('share/' + package_name + '/launch', glob('launch/*')),
    ('share/' + package_name + '/urdf', glob('urdf/*')),
]

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ] + other_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kyleberkson',
    maintainer_email='kyleberkson@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'robot_node = pingpong.robot_node:main',
            'sim_node = pingpong.simulation.sim_node:main',
            'shot_gui = pingpong.simulation.gui_node:main',
        ],
    },
)
