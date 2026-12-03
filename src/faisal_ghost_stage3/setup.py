from setuptools import setup

package = 'faisal_ghost_stage3'
setup(
    name=package, version='5.0.0', packages=[package],
    data_files=[('share/ament_index/resource_index/packages', ['resource/' + package]),
                ('share/' + package, ['package.xml'])],
    install_requires=['setuptools', 'numpy', 'scipy', 'numba'], zip_safe=True,
    include_package_data=False,
    maintainer='Faisal Zahid', maintainer_email='faisal@example.invalid',
    description='Sensor-only Stage 3 practice-learning racing controller',
    license='MIT',
    entry_points={'console_scripts': ['controller = faisal_ghost_stage3.node:main']},
)
