from setuptools import setup

package_name = 'husky_sensor_sim'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config',
            ['config/encoder_faults.yaml',
             'config/imu_faults.yaml',
             'config/gps_faults.yaml']),
        ('share/' + package_name + '/launch',
            ['launch/noisy_odom.launch.py',
             'launch/imu_fault_injector.launch.py',
             'launch/gps_fault_injector.launch.py',
             'launch/fault_web.launch.py']),
        ('share/' + package_name + '/web',
            ['husky_sensor_sim/web/index.html']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='akr',
    maintainer_email='akr.workspace@gmail.com',
    description='Sensor fault injection for Husky simulation',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'noisy_wheel_odom = husky_sensor_sim.noisy_wheel_odom:main',
            'imu_fault_injector = husky_sensor_sim.imu_fault_injector:main',
            'gps_fault_injector = husky_sensor_sim.gps_fault_injector:main',
            'gps_odom = husky_sensor_sim.gps_odom:main',
            'fault_web = husky_sensor_sim.fault_web:main',
        ],
    },
)
