import os
from glob import glob

from setuptools import setup

package_name = 'aiasf_scenarios'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    # Without this colcon falls back to `setup.py test` (unittest), which
    # discovers nothing here and reports a green "Ran 0 tests".
    tests_require=['pytest'],
    zip_safe=True,
    maintainer='akr',
    maintainer_email='akr.workspace@gmail.com',
    description='Scripted scenario runner for reproducible fault-injection data collection',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'scenario_driver = aiasf_scenarios.scenario_driver:main',
            'run_scenario = aiasf_scenarios.run_scenario:main',
            'run_matrix = aiasf_scenarios.run_matrix:main',
            'check_pilot = aiasf_scenarios.pilot_gates:main',
        ],
    },
)
