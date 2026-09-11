from setuptools import find_packages, setup

package_name = 'husky_plotter'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', [
            'launch/path_plot.launch.py',
            'launch/error_plot.launch.py',
            'launch/error_time_plot.launch.py',
        ]),
        ('share/' + package_name + '/config', [
            'config/path_plot.yaml',
            'config/error_plot.yaml',
            'config/error_time_plot.yaml',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='akr',
    maintainer_email='akr.workspace@gmail.com',
    description='Real-time localization plotters for Husky',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'realtime_path_plotter  = husky_plotter.realtime_path_plotter:main',
            'realtime_error_plotter = husky_plotter.realtime_error_plotter:main',
            'realtime_error_time_plotter = husky_plotter.realtime_error_time_plotter:main',
        ],
    },
)
