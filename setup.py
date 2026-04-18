from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'shared_control'
data_files=[
    ('share/ament_index/resource_index/packages',
        ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    (os.path.join("share", package_name, "config"), glob("config/*.*")),
    (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*')))
    ]

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Maggie Collier',
    maintainer_email='macollie@andrew.cmu.edu',
    description='Shared Control code for HARP Lab',
    license='BSD',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'arbitration_display = shared_control.arbitration.arbitration_display:main',
            'dial_to_joy_publisher = shared_control.arbitration.dial_to_joy_publisher:main',
            'shared_control_handler = shared_control.shared_control_handler:main',
            'arb_param_monitor = shared_control.arbitration.arb_param_monitor:main'
        ],
    },
)
