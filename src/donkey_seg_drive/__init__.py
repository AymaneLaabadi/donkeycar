"""Learned driver (work in progress): road mask -> steering + road-state class (CNN), state sequence -> throttle/brake (LSTM).

Kept from the geometric driver (master branch): car/camera calibration, low-level actuation used by the teacher,
lap scoring from ground truth, sim session helpers.

    python -m donkey_seg_drive.calibrate                       # once per sim build / camera -> drive_calib.json

Units: world metres throughout (the sim sends speed/position divided by 8; see geometry.to_world).
"""

__version__ = "0.2.0"
