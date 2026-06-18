from setuptools import find_packages, setup

package_name = 'rl_pid_tuner'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sonnguyen',
    maintainer_email='sonnguyen@todo.todo',
    description='Adaptive PID Tuning for Drone using Reinforcement Learning (PPO + PX4 SITL)',
    license='Apache-2.0',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'state_listener = rl_pid_tuner.state_listener:main',
            'train= rl_pid_tuner.train:main',
            'test_model     = rl_pid_tuner.test_model:main',
            'live_ai_tester = rl_pid_tuner.live_ai_tester:main',
        ],
    },
)
