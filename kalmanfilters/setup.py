from setuptools import setup

package_name = 'kalmanfilters'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config',
            ['config/ekf_local.yaml',
             'config/ekf_global.yaml']),
        ('share/' + package_name + '/launch',
            ['launch/ekf.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='akr',
    maintainer_email='akr.workspace@gmail.com',
    description='Hand-rolled EKF (local + global) for Husky',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'ekf_local = kalmanfilters.ekf_local_node:main',
            'ekf_global = kalmanfilters.ekf_global_node:main',
        ],
    },
)
