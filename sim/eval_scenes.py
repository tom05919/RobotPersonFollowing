"""Scenes where the person is really gone, so search (conditions 4 and 5) and
the beacon have something to do. In W2's blind corner and T-junction the
LiDAR keeps seeing your legs round the corner, so the filter never loses you
and search never starts. Here you walk fast through a doorway and stand in a
room: no line of sight from the hallway, and a constant-velocity prediction
runs on past the door.

They use sim_world's parts and Scene, and sim/evaluate.py runs them with the
plan's scenes (they are not in run_scenes.py's list).
"""
from sim_world import Route, Scene, wall

FAST = 1.2   # m/s, faster than the robot's 0.5 m/s, so it falls behind

EXTRA_SCENES = {s.name: s for s in [
    # The T-junction, but after turning right you step through a door on the
    # far side into a room and stand there, out of sight of the junction.
    Scene("side-room", "you turn right at a T, then step through a door into a room and stand", 25.0,
          [Route([(1.5, 0.0), (3.3, 0.0), (3.3, -3.0), (4.6, -3.0), (5.5, -2.0)], speed=FAST, start=1.0)],
          [wall(-1.0, 0.8, 2.5, 0.8), wall(2.5, 0.8, 2.5, 6.0),
           wall(-1.0, -0.8, 2.5, -0.8), wall(2.5, -0.8, 2.5, -6.0),
           wall(-1.0, -0.8, -1.0, 0.8), wall(2.5, -6.0, 4.1, -6.0),
           wall(4.1, 6.0, 4.1, -2.55), wall(4.1, -3.45, 4.1, -6.0),          # door at y -3.45..-2.55
           wall(4.1, -1.5, 7.0, -1.5), wall(7.0, -1.5, 7.0, -5.0), wall(7.0, -5.0, 4.1, -5.0)]),
    # A hallway with two doors on the left; you go through the far one and stand.
    Scene("two-doors", "you walk down a hallway, through the second of two doors, and stand inside", 25.0,
          [Route([(1.2, 0.0), (5.45, 0.0), (5.45, 1.6), (6.4, 2.6)], speed=FAST, start=1.0)],
          [wall(-1.0, -0.8, 10.0, -0.8), wall(10.0, -0.8, 10.0, 0.8), wall(-1.0, -0.8, -1.0, 0.8),
           wall(-1.0, 0.8, 2.0, 0.8), wall(2.9, 0.8, 5.0, 0.8), wall(5.9, 0.8, 10.0, 0.8),  # doors
           wall(1.0, 0.8, 1.0, 3.5), wall(1.0, 3.5, 7.0, 3.5), wall(3.95, 0.8, 3.95, 3.5),
           wall(7.0, 0.8, 7.0, 3.5)]),
    # Through a room and out its far door into a back corridor, then 3.5 m on:
    # they stop well past where a look round the last-seen point can see, so
    # only going on to search (frontiers) finds them.
    Scene("through-room", "you go through a room, out its far door, and 3.5 m along a back corridor", 35.0,
          [Route([(1.2, 0.0), (3.45, 0.0), (3.45, 1.5), (5.45, 3.0), (5.45, 4.8), (9.0, 4.8)],
                 speed=FAST, start=1.0)],
          [wall(-1.0, -0.8, 8.0, -0.8), wall(8.0, -0.8, 8.0, 0.8), wall(-1.0, -0.8, -1.0, 0.8),
           wall(-1.0, 0.8, 3.0, 0.8), wall(3.9, 0.8, 8.0, 0.8),                  # door into the room
           wall(1.5, 0.8, 1.5, 5.6), wall(6.5, 0.8, 6.5, 4.0),
           wall(1.5, 4.0, 5.0, 4.0), wall(5.9, 4.0, 10.0, 4.0),                  # door out the back
           wall(1.5, 5.6, 10.0, 5.6), wall(10.0, 4.0, 10.0, 5.6)]),
]}
