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
CAM_PITCH_DEG = 0.0       # MEASURE: camera tilt standing still, nose up positive (the follow
                          # page shows the aim a whole person implies: "aim seen")
EDGE_MARGIN_PX = 4        # a box edge this close to the frame edge counts as cut off
FOOT_MARGIN = 0.04        # leg boxes can end about 3% of the image above cropped feet
PART_RATIOS = (0.6, 0.85)  # feet nearer than the box height says by this much: from all of
                          # them (0.85) to only part of them (0.6), blended in between so the
                          # distance never jumps as the lean reading wobbles. Legs: 0.5
                          # (0.69 with the aim believed 4 deg too high); a whole person with
                          # the aim believed 2 deg too low: 0.82 at 2.5 m
SMALLEST_PART = 0.5       # YOLO's smallest box on a person (their legs), as a share of their height
AIM_MARGIN_PX = 12        # implied_pitch() wants head and feet at least this far inside the picture


def _focal_px(width_px, hfov_deg):
    """Focal length in pixels (the same both ways: square pixels)."""
    return (width_px / 2) / math.tan(math.radians(hfov_deg) / 2)


def bearing_deg(cx_px, width_px, hfov_deg):
    """Angle of image column cx_px off the camera's centre line, left positive."""
    return math.degrees(math.atan((width_px / 2 - cx_px) / _focal_px(width_px, hfov_deg)))


def _depth_from_height(y1, y2, frame_h, f, cam_height_m):
    """How far ahead (along the floor, straight out from the camera) a
    PERSON_HEIGHT_M person spans rows y1 (head) to y2 (feet). The angle between
    head and feet doesn't depend on where the camera is aimed. If part of them
    is outside the picture, the most they can be away."""
    spans = math.atan((frame_h / 2 - y1) / f) + math.atan((y2 - frame_h / 2) / f)
    if spans <= 0:
        return math.inf
    t, p, h = math.tan(spans), PERSON_HEIGHT_M, cam_height_m
    # tan(atan((p - h) / z) + atan(h / z)) = t, solved for z.
    return (p + math.sqrt(p * p + 4 * t * t * (p - h) * h)) / (2 * t)


def implied_pitch(box, frame_w, frame_h, hfov_deg, cam_height_m):
    """The camera's tilt (degrees, nose up +) that a whole person in box means,
    or None unless their head and feet are both well inside the picture. Their
    height in the picture gives how far they are; where their feet are then
    gives the aim."""
    _, y1, _, y2 = box
    if y1 < AIM_MARGIN_PX or y2 > frame_h - AIM_MARGIN_PX or y2 <= y1:
        return None
    f = _focal_px(frame_w, hfov_deg)
    depth = _depth_from_height(y1, y2, frame_h, f, cam_height_m)
    feet_below_axis = math.atan((y2 - frame_h / 2) / f)
    return math.degrees(feet_below_axis - math.atan(cam_height_m / depth))


def distance_m(box, frame_w, frame_h, hfov_deg, cam_height_m, pitch_deg):
    """Distance to the person in box (x1, y1, x2, y2), in metres, or None if unknown.
    Their range along the floor: box height and feet both give depth along the
    camera's axis, which is shorter for someone off to the side.

    Whole person in frame: from the box height and PERSON_HEIGHT_M, unless
    where their feet meet the floor is much nearer (PART_RATIOS): then the box
    is round only part of them (YOLO boxing their legs) and the feet are
    right, but never nearer than if the box were SMALLEST_PART of them (a
    wrong --pitch then gives too long a gap, not a robot that thinks you're
    close). In between, a blend of the two.
    Head cut off but feet in frame: from the feet, but no further than the part
    in view allows (if the whole person were that tall in the picture they'd be
    this close), nor than where their head would just fit in the picture. The
    feet ray moves a lot with a small pitch error, so pass the camera's pitch at
    the moment of the picture (the robot leans as it drives).
    Feet cut off: None (see closer_than()).
    """
    x1, y1, x2, y2 = box
    if y2 - y1 <= 0:
        return None
    f = _focal_px(frame_w, hfov_deg)
    to_range = 1 / math.cos(math.radians(bearing_deg((x1 + x2) / 2, frame_w, hfov_deg)))
    top_cut = y1 <= EDGE_MARGIN_PX
    bottom_cut = y2 >= frame_h * (1 - FOOT_MARGIN)
    if bottom_cut:
        return None
    from_height = _depth_from_height(y1, y2, frame_h, f, cam_height_m)  # head cut off: the most
    below_horizon = math.atan((y2 - frame_h / 2) / f) - math.radians(pitch_deg)
    from_feet = cam_height_m / math.tan(below_horizon) if below_horizon > 0 else None
    if not top_cut:
        low, high = PART_RATIOS
        ratio = from_feet / from_height if from_feet is not None else 1.0
        if ratio >= high:
            return from_height * to_range
        if ratio <= low:                             # a box round their legs, not all of them
            return max(from_feet, SMALLEST_PART * from_height) * to_range
        w = (high - ratio) / (high - low)
        return ((1 - w) * from_height + w * from_feet) * to_range
    if from_feet is None:
        return None                  # that ray never meets the floor
    # Their head is above the picture: nearer than where a head would just fit.
    top_above_horizon = math.atan((frame_h / 2) / f) + math.radians(pitch_deg)
    if 0 < top_above_horizon < math.pi / 2:
        from_height = min(from_height, (PERSON_HEIGHT_M - cam_height_m) / math.tan(top_above_horizon))
    return min(from_feet, from_height) * to_range


HEAD_MIN_M = 1.0          # the lowest head top the near bound allows for: a seated adult, a child
WIDTH_MIN_M = 0.22        # the narrowest a person is in the picture: side-on, arms in
MIN_TILT_MARGIN_DEG = 5.0 # the robot leans; this much more tilt only loosens the bound


def min_distance_m(box, frame_w, frame_h, hfov_deg, cam_height_m, pitch_deg):
    """The nearest the person in box (x1, y1, x2, y2) can be, in metres, or None.

    With the top of their box in the picture, their head is at least HEAD_MIN_M
    up, so it can't be nearer than where that height would sit at the box top.
    With both sides of the box in the picture, they are at least WIDTH_MIN_M
    wide, so they can't be nearer than where that width would fill the box.
    Either holds whatever hides their legs; a box cut short anywhere only gives
    a looser bound. On the robot (2026-12-14) a trash can 0.5 m away hid the
    legs of someone 1.3 m away, and its 0.5 m was taken as theirs.
    """
    x1, y1, x2, y2 = box
    f = _focal_px(frame_w, hfov_deg)
    bounds = []
    if y1 > EDGE_MARGIN_PX:
        above = math.atan((frame_h / 2 - y1) / f) + math.radians(pitch_deg + MIN_TILT_MARGIN_DEG)
        if 0 < above < math.pi / 2:
            bounds.append((HEAD_MIN_M - cam_height_m) / math.tan(above))
    if x1 > EDGE_MARGIN_PX and x2 < frame_w - EDGE_MARGIN_PX and x2 > x1:
        spread = math.atan((x2 - frame_w / 2) / f) - math.atan((x1 - frame_w / 2) / f)
        if 0 < spread < math.pi:
            bounds.append((WIDTH_MIN_M / 2) / math.tan(spread / 2))
    return max(bounds) if bounds else None


def closer_than(box, frame_w, frame_h, hfov_deg, cam_height_m, pitch_deg):
    """For a person whose feet are below the picture: the most they can be away,
    in metres (range, as distance_m()); None if their feet are in view.

    Their feet are nearer than where the bottom of the picture meets the floor,
    and they're nearer than if all of them were the box's height in the picture.
    """
    x1, y1, x2, y2 = box
    if y2 < frame_h * (1 - FOOT_MARGIN) or y2 - y1 <= 0:
        return None
    f = _focal_px(frame_w, hfov_deg)
    to_range = 1 / math.cos(math.radians(bearing_deg((x1 + x2) / 2, frame_w, hfov_deg)))
    bound = _depth_from_height(y1, y2, frame_h, f, cam_height_m)
    edge_below_horizon = math.atan((min(y2, frame_h) - frame_h / 2) / f) - math.radians(pitch_deg)
    if edge_below_horizon > 0:
        bound = min(bound, cam_height_m / math.tan(edge_below_horizon))
    return bound * to_range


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
