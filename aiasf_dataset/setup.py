from setuptools import setup

package_name = 'aiasf_dataset'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='akr',
    maintainer_email='akr.workspace@gmail.com',
    description='Offline bag-to-CSV exporter for the adaptive-R reliability model',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'export_bag_to_csv = aiasf_dataset.export_run:main',
            'calibrate_r_base = aiasf_dataset.calibrate_r_base:main',
        ],
    },
)
