"""Archived Gen1 limits only. For new models use candidates.PoseReview."""

import numpy as np

ARM_SIDES = ("left", "right")

# Wuji Hand position limits from the ROS descriptions loaded by
# wujihand_bringup: wuji_hand_description/urdf/{left,right}-ros.urdf.
# Axis 0 follows ARM_SIDES; each row is finger1_joint1..4, ..., finger5_joint1..4.
# Fixed fingertip joints are not part of the 20-position JointState command.
HAND_JOINT_LOWER = np.asarray(
    [
        [
            0.0583, -0.1199, -0.4646, -0.4570,
            -0.1560, -0.4095, -0.4839, -0.4723,
            -0.1569, -0.3977, -0.4847, -0.4671,
            -0.1507, -0.4101, -0.4747, -0.4729,
            -0.1578, -0.4103, -0.4733, -0.4662,
        ],
        [
            0.0368, -0.1576, -0.4638, -0.4829,
            -0.1611, -0.4044, -0.4714, -0.4644,
            -0.1719, -0.4014, -0.4632, -0.4697,
            -0.1601, -0.4134, -0.4782, -0.4825,
            -0.1674, -0.4203, -0.4804, -0.4705,
        ],
    ],
    dtype=np.float64,
)
HAND_JOINT_UPPER = np.asarray(
    [
        [
            1.5941, 0.9335, 1.5639, 1.5684,
            1.5619, 0.2921, 1.5466, 1.5754,
            1.5536, 0.3115, 1.5411, 1.5788,
            1.5636, 0.3014, 1.5526, 1.5718,
            1.5632, 0.2949, 1.5560, 1.5760,
        ],
        [
            1.6125, 0.9312, 1.5607, 1.5451,
            1.5588, 0.3054, 1.5504, 1.5753,
            1.5496, 0.2996, 1.5613, 1.5702,
            1.5534, 0.3161, 1.5448, 1.5550,
            1.5539, 0.2931, 1.5420, 1.5709,
        ],
    ],
    dtype=np.float64,
)
