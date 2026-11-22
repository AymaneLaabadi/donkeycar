"""Drive the car from a road mask: mask -> bird's-eye corridor -> min-curvature path -> pure pursuit + speed.

    python -m donkey_seg_drive.calibrate                       # once per sim build / camera -> drive_calib.json
    python -m donkey_seg_drive.drive --seed 123456             # sim's own mask (controller test)
    python -m donkey_seg_drive.drive --scene warren --mask model --run runs/<run>

The only driving input is the segmentation of the car's camera (plus speed and yaw, i.e. wheel odometry
and IMU). Ground truth (cte, hit, track centreline) is used for lap scoring only.
Units: world metres throughout (the sim sends speed/position divided by 8; see geometry.to_world).
"""

__version__ = "0.1.0"
