"""Camera geometry: where a person's box in the picture is, in the robot's world.

Pure math (no numpy, no OpenCV), so the tests run anywhere. Pinhole model with
square pixels and the optical centre in the middle of the frame. The real lens
is a wide angle one with barrel distortion, so expect a few degrees of error
towards the edges until it's calibrated.
"""
import math

PERSON_HEIGHT_M = 1.7     # assumed height of the person being followed
HFOV_DEG = 100.0          # MEASURE: horizontal field of view of the ELP L21 2.1 mm lens (placeholder)
CAM_HEIGHT_M = 0.40       # MEASURE: lens above the floor (127 mm mast on the Jetson case lid; placeholder)
CAM_PITCH_DEG = 0.0       # camera tilt, nose up positive
EDGE_MARGIN_PX = 4        # a box edge this close to the frame edge counts as cut off


def _focal_px(width_px, hfov_deg):
    """Focal length in pixels (the same both ways: square pixels)."""
    return (width_px / 2) / math.tan(math.radians(hfov_deg) / 2)


def bearing_deg(cx_px, width_px, hfov_deg):
    """Angle of image column cx_px off the camera's centre line, left positive."""
    return math.degrees(math.atan((width_px / 2 - cx_px) / _focal_px(width_px, hfov_deg)))


def distance_m(box, frame_w, frame_h, hfov_deg, cam_height_m, pitch_deg):
    """Distance to the person in box (x1, y1, x2, y2), in metres, or None if unknown.

    Whole person in frame: from the box height and PERSON_HEIGHT_M.
    Head cut off but feet in frame: from where the feet meet the floor (camera
    height and pitch). Feet cut off: None.
    """
    _, y1, _, y2 = box
    if y2 - y1 <= 0:
        return None
    f = _focal_px(frame_w, hfov_deg)
    top_cut = y1 <= EDGE_MARGIN_PX
    bottom_cut = y2 >= frame_h - EDGE_MARGIN_PX
    if bottom_cut:
        return None
    if not top_cut:
        return PERSON_HEIGHT_M * f / (y2 - y1)
    below_horizon = math.atan((y2 - frame_h / 2) / f) - math.radians(pitch_deg)
    if below_horizon <= 0:
        return None                  # that ray never meets the floor
    return cam_height_m / math.tan(below_horizon)


def pick_track(tracks, x, y, frame_w):
    """The track a click at (x, y) means, from tracks [(track_id, (x1, y1, x2, y2)), ...].

    The smallest box containing the point; else the box whose centre is nearest,
    if within 10% of the frame width; else None.
    """
    inside = [(abs((x2 - x1) * (y2 - y1)), tid) for tid, (x1, y1, x2, y2) in tracks
              if x1 <= x <= x2 and y1 <= y <= y2]
    if inside:
        return min(inside)[1]
    near = [(math.hypot((x1 + x2) / 2 - x, (y1 + y2) / 2 - y), tid)
            for tid, (x1, y1, x2, y2) in tracks]
    if near:
        dist, tid = min(near)
        if dist <= 0.1 * frame_w:
            return tid
    return None
