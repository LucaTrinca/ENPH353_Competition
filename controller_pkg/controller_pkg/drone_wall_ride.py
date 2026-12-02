#!/usr/bin/env python3
"""Drone wall ride: follow the arena walls from the spawn to the far corners.

Route (the wall is always on the drone's right):
  1. take off to the ride altitude drifting gently away from the south wall
     (only 0.25 m behind the spawn), turning to face +x on the way up; once
     the right sensor sees the south wall hold the distance to it, and start
     riding as soon as it's at height and within 0.3 rad of +x (the ride
     finishes the turn)
  2. ride the south (long) wall to the east corner
  3. turn left 90 deg and ride the east (short) wall to the north-east corner
  4. turn left again and ride the north wall west (0.5 m/s) toward the tunnel
     until clue 7 (beside the tunnel's east face) covers clue7_stop_area of
     the front image, and hold there clue7_dwell s: reading that board earns
     the tunnel bonus (+5). (tunnel_touch:=true is the older way: on to the
     tunnel low (0.28 m), push against it for 2 s, which also resets x and y
     at its known face, then back off.)
  5. up and over to clue 8: climb at once while moving 0.5 m south off the
     north wall (0.4 m/s up to 1.0 m, then 0.2 m/s so the optical flow over a
     0.4 s baseline keeps working) to 2.3 m (altimeter; the plateau is
     1.82 m). Once backed off and 1.0 m up (clear of the tunnel) it climbs and
     flies toward the plateau at once, staying east of its slope until
     nearly at 2.3 m. The cross ends once the downward range sensor has had
     the plateau under the drone for 1 s (the ground jumps up to ~0.5 m
     below; dead reckoning falls ~0.4 m short here), and that sensor keeps
     at least 0.3 m of clearance. Then west, steering by clue 8's direction
     in the front camera (holding a point that moves at 0.3 m/s while the
     board is small, 0.15 m/s once it covers 2% of the image) until it's
     big enough to read, and hold there
  6. done: hover; the timer is stopped once clue_finder has submitted

Clue 6 faces west, 0.64 m in from the south wall (y = -1.71, x random in
3.0 - 3.41), so it can't be seen from the wall line. It is found with
landmarks, not the dead-reckoned x (which drifts 30 - 60% over the lake):
  - when clue_finder has read clue 5 (location 5) from the left camera and
    the drone has gone clue6_clear_distance further (past the trees that
    stand on clue 6's line near clue 5), it steps out onto clue 6's line:
    wall distance 1.04 m, still measured by the right range sensor - or, if
    that comes first, as soon as the down camera sees the river under the
    wall line (pale grey-blue water, from x 0.3 to 2.9 along it): a fixed
    landmark ~2.7 m before clue 6, which also resets x there. (The last
    resort, if neither happens: the dead-reckoned x passing clue6_fallback_x.)
  - it flies east along the line slowly until the front camera sees clue 6
    big enough to read (clue_finder's /drone/board_bearing), holds there so
    it can be read, then steps back to the wall and carries on. It gives up
    after clue6_timeout s. (Flying past it would go over it: the board's top
    is 0.20 m up, the drone rides at 0.35 m.)

Sensors:
  - /right_depth  - a 32 x 4 strip of depth pixels looking right. Each column
    is a different bearing, so a line fit gives both the distance to the wall
    and the wall's angle relative to the drone (used to correct the yaw).
  - /front_depth  - an 8 x 4 strip looking ahead, finds the corner wall
  - /altimeter    - ride height (above the start), flat except the lake
  - /imu + down camera optical flow - velocity, and the distance travelled
    along each wall (the front wall is only trusted after most of the wall's
    length, so trees in the way don't look like a corner)

The cameras and clue boards are handled by a separate process, clue_finder
(started by the same launch file), so camera work can never slow this
control loop down. This node tells it what it's doing on /drone/state and
/drone/status. At the final corner it waits for /drone/clues_flushed (the
last boards in view have been read and submitted) before stopping the timer.

Control works in accelerations (m/s^2), sent as forces (x drone_mass) on /cmd_vel.
The world's wind force is proportional to mass (WindEffects), so it pushes a
20 kg drone as hard as a light one - up to ~1.8 m/s^2 here. A disturbance
observer (IMU acceleration minus the commanded acceleration, low-passed)
measures that push and the controller cancels it.

Topics used: /clock, /imu, /altimeter, /down_camera/image_raw, /down_depth,
             /right_depth, /front_depth, /drone/clues_flushed (sub),
             /cmd_vel, /score_tracker, /drone/pose_estimate, /drone/state,
             /drone/status (pub).
"""
import math
import warnings

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from ros_gz_interfaces.msg import Altimeter
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Empty, String

from controller_pkg.course_map import START
from controller_pkg.imu_utils import level_acceleration
from controller_pkg.lane_follower import PID
from controller_pkg.optical_flow import GroundVelocityEstimator

# Sensor mounting (drone.urdf.xacro / drone_gazebo.xacro)
DOWN_CAMERA_HEIGHT_OFFSET = 0.01
RIGHT_RANGE_Y = -0.06     # m, right range sensor offset from the centre (body y)
RIGHT_RANGE_FOV = 1.2     # rad
FRONT_RANGE_X = 0.16      # m, front range sensor offset from the centre (body x)

# Walls ridden, in order: (name, wall direction = drone heading [rad],
# expected length [m] from where the leg starts to the corner stop point)
LEGS = [
    ('south wall', 0.0, 11.1),
    ('east wall', math.pi / 2.0, 4.8),
    ('north wall', math.pi, 1.9),       # to the tunnel
]
# States in which the drone is high above the ground (ground clearance floor applies)
HIGH_STATES = ('CLIMB', 'CROSS', 'CLUE8', 'CLUE8_HOLD', 'DONE')
# States the stuck watchdog watches (the rest wait on purpose)
WATCHED_STATES = ('TAKEOFF', 'TURN', 'RIDE', 'BACK_OFF', 'CLIMB', 'CROSS', 'CLUE8')
# Arena walls (collision planes, fast_empty.sdf): the drone rides the y = -2.75,
# x = +6 and y = +2.75 walls
EAST_WALL_X = 6.0
SOUTH_WALL_Y = -2.75
NORTH_WALL_Y = 2.75


def clamp(value, limit):
    return max(-limit, min(limit, value))


def wrap(angle):
    return math.remainder(angle, 2.0 * math.pi)


def fit_wall(depth, fov, max_range):
    """Fit a straight wall to a right-looking depth strip.

    Returns (distance from the sensor, angle) or None, where angle = drone
    heading - wall direction (negative = the drone is yawed toward the wall,
    so the wall gets closer going forward)."""
    rows = depth[1:-1] if depth.shape[0] > 2 else depth
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # columns with no valid pixel
        d = np.nanmedian(np.where(np.isfinite(rows), rows, np.nan), axis=0)
    width = d.size
    f = (width / 2.0) / math.tan(fov / 2.0)
    u = np.arange(width) + 0.5 - width / 2.0
    ok = np.isfinite(d) & (d > 0.1) & (d < max_range)
    if ok.sum() < 8:
        return None
    # Sensor frame: x = forward along the drone, y = depth (away to the right).
    # Image right = toward the drone's back.
    x = -d[ok] * u[ok] / f
    y = d[ok]
    # Least squares, then refit without the outliers (trees, cars)
    inliers = np.ones(x.size, bool)
    for _ in range(2):
        if inliers.sum() < 8:
            return None
        m, c = np.polyfit(x[inliers], y[inliers], 1)
        residual = np.abs(y - (m * x + c)) / math.sqrt(1.0 + m * m)
        inliers = residual < 0.03
    if inliers.sum() < 8 or np.ptp(x[inliers]) < 0.15:
        return None
    rms = float(np.sqrt(np.mean(residual[inliers] ** 2)))
    if rms > 0.015:
        return None
    # y = m x + c: the wall gets closer going forward when m < 0
    angle = math.atan(m)
    return c * math.cos(angle), angle


class DroneWallRide(Node):

    def __init__(self):
        super().__init__('drone_wall_ride')

        # Team ID and password: max 8 characters each, no spaces or commas
        self.declare_parameter('team_id', 'TeamFizz')
        self.declare_parameter('team_password', 'pass1234')
        self.declare_parameter('drone_mass', 20.0)          # kg, must match the URDF
        self.declare_parameter('down_camera_fov_deg', 134.0)
        self.declare_parameter('ride_altitude', 0.35)       # m above the start (walls are 0.5 m tall)
        self.declare_parameter('wall_distance', 0.4)        # m, drone centre to the wall
        self.declare_parameter('corner_distance', 0.4)      # m, drone centre to the wall ahead at a corner
        self.declare_parameter('cruise_speed', 0.35)        # m/s along the walls while a clue board is in view
        self.declare_parameter('fast_speed', 0.8)           # m/s along the walls with no board in view
        # (clue_finder sees a board in view ~5 times a second, and its detections
        # rarely drop out for more than 0.5 s: long enough to bridge those)
        self.declare_parameter('board_slow_time', 0.6)      # s at cruise_speed after any camera last saw a board
        # The east wall: nothing to slow down for (clue 7, seen far off from it,
        # is read up close from the north wall), so as fast as it goes
        self.declare_parameter('east_wall_speed', 1.5)      # m/s
        self.declare_parameter('on_line_tolerance', 0.2)    # m off the wall line still counted as on it (fast)
        # Corner turns: start riding the next wall within this of its direction
        # (the ride finishes the turn), turning at up to turn_yaw_rate
        self.declare_parameter('turn_ride_yaw', 0.3)        # rad
        self.declare_parameter('turn_yaw_rate', 0.9)        # rad/s
        self.declare_parameter('corner_gate', 0.6)          # fraction of a wall's length before the wall ahead counts
        self.declare_parameter('max_wall_range', 1.5)       # m, right range readings beyond this are ignored
        self.declare_parameter('wall_search_speed', 0.3)    # m/s sideways toward the wall when it's lost (was 0.15)
        # Gains and limits are accelerations (m/s^2 per unit of error)
        self.declare_parameter('wall_kp', 3.0)              # per m
        self.declare_parameter('wall_kd', 3.0)              # per m/s
        self.declare_parameter('speed_kp', 1.5)             # per m/s
        self.declare_parameter('approach_gain', 0.8)        # m/s of speed per m from the corner stop point
        self.declare_parameter('position_kp', 3.0)          # hover / takeoff hold, per m
        self.declare_parameter('position_kd', 4.0)          # per m/s
        self.declare_parameter('max_horizontal_accel', 3.0)  # controller output, before the wind cancel
        self.declare_parameter('disturbance_tau', 0.3)      # s, low-pass of the measured push (0 = off)
        self.declare_parameter('max_disturbance', 2.0)      # m/s^2 (the strongest gusts are ~1.8)
        self.declare_parameter('altitude_kp', 3.0)
        self.declare_parameter('altitude_ki', 0.5)
        self.declare_parameter('altitude_kd', 3.0)
        self.declare_parameter('max_vertical_accel', 3.0)
        self.declare_parameter('max_climb_rate', 0.3)       # m/s
        self.declare_parameter('yaw_kp', 2.0)               # rad/s per rad
        self.declare_parameter('max_yaw_rate', 0.6)         # rad/s
        # Takeoff: turn to face along the south wall while climbing (from this
        # height, clear of the ground), and start riding once at height and
        # within takeoff_ride_yaw of the wall's direction
        self.declare_parameter('takeoff_turn_altitude', 0.12)  # m above the ground (downward range)
        self.declare_parameter('takeoff_yaw_rate', 0.9)     # rad/s
        self.declare_parameter('takeoff_ride_yaw', 0.3)     # rad
        self.declare_parameter('wall_yaw_gain', 0.05)       # yaw correction per wall fit (30 Hz)
        self.declare_parameter('flow_gain', 0.3)
        self.declare_parameter('flow_max_yaw_rate', 0.2)
        self.declare_parameter('flow_max_vertical_speed', 0.15)
        self.declare_parameter('flow_crop', 0.35)           # keeps the wall beside the drone out of view
        self.declare_parameter('flow_min_texture', 6.0)
        self.declare_parameter('flow_min_isotropy', 0.0)    # > 0: along a lone straight edge only the motion across it counts
        self.declare_parameter('sensor_timeout', 0.3)       # s
        self.declare_parameter('contact_decay_tau', 1.0)    # s, wind estimate fades while touching a wall
        # Tunnel and clue 8 (see the module docstring)
        self.declare_parameter('tunnel_wall_distance', 0.45)  # m from the north wall = the tunnel's line (y 2.3)
        self.declare_parameter('tunnel_altitude', 0.28)     # m, low enough to hit the arch's east face
        self.declare_parameter('tunnel_speed', 0.25)        # m/s, 0.08 once the tunnel is within 0.6 m
        self.declare_parameter('tunnel_touch_time', 2.0)    # s of gentle push after reaching it
        self.declare_parameter('tunnel_touch_x', 3.73)      # m, drone centre x when touching its east face
        self.declare_parameter('tunnel_timeout', 40.0)      # s on the north wall before giving up
        # Tunnel bonus (rules update): reaching within 1 m^3 of the tunnel OR reading
        # the clue board next to it (clue 7, 0.3 m from its east face) earns it.
        # False = no touch: ride the north wall until clue 7 is big in the front
        # camera, hold there, then climb straight away (saves the slow approach,
        # the push and the back-off). True = the old touch (also resets x and y)
        self.declare_parameter('tunnel_touch', False)
        self.declare_parameter('clue7_speed', 0.5)          # m/s along the north wall toward it
        # The left camera's first view from the corner (~0.8%) misreads look-alike
        # values; the front camera's close view (~4.6% at the old approach) never did
        self.declare_parameter('clue7_stop_area', 0.025)    # board fraction of the front image to stop at
        self.declare_parameter('clue7_dwell', 1.5)          # s held there (~7 views for the reader)
        self.declare_parameter('clue7_max_travel', 1.5)     # m from the corner: stop anyway (the tunnel is ~1.7 m)
        self.declare_parameter('cruise_altitude', 2.3)      # m above the start, crossing to the plateau
        # Up to cross_climb_altitude the optical flow is ignored while climbing
        # anyway (it allows only 0.15 m/s there), so climb quickly; above it,
        # gently so the flow (0.4 s baseline) keeps working. (0.3 m/s above it
        # was tried: the cross is no quicker - its horizontal speed sets its
        # length - and dead reckoning drifted ~0.8 m south, missing clue 8)
        self.declare_parameter('low_climb_rate', 0.4)       # m/s, below cross_climb_altitude
        self.declare_parameter('high_climb_rate', 0.2)      # m/s, above it
        self.declare_parameter('flow_max_high_vertical_speed', 0.3)  # m/s, above 1 m (0.4 s baseline: a few % zoom)
        # The climb starts during the back-off, once this far off the tunnel
        self.declare_parameter('back_off_climb_distance', 0.2)  # m
        # Aim a little west of the plateau's middle (2.0): the dead-reckoned cross
        # tends to fall ~0.8 m short (the down camera sees ground at very
        # different depths here), and the approach to clue 8 is visual anyway
        self.declare_parameter('plateau_x', 1.7)            # m, plateau (1.82 m high) spans x 1.0 - 2.5
        self.declare_parameter('plateau_y', 1.2)
        self.declare_parameter('cross_speed', 0.3)          # m/s
        # Climb and cross at once: the cross starts at this height (clear of the
        # tunnel, 0.62 m, and high enough for the optical flow to work while
        # climbing) and the climb carries on. Until within 0.1 m of
        # cruise_altitude the drone stays east of plateau_edge_x (the plateau's
        # east slope starts at ~2.4). cross_climb_altitude >= cruise_altitude
        # = climb first, then cross
        self.declare_parameter('cross_climb_altitude', 1.0)  # m above the start
        self.declare_parameter('plateau_edge_x', 2.8)       # m
        self.declare_parameter('agl_floor', 0.3)            # m, minimum ground clearance when high up
        self.declare_parameter('plateau_range', 0.7)        # m, ground closer than this below = over the plateau
        # The cross ends once the plateau has been under the drone this long (the
        # dead-reckoned cross falls short; it carries on west up to cross_overshoot)
        self.declare_parameter('plateau_confirm_time', 1.0)  # s
        self.declare_parameter('cross_overshoot', 1.0)      # m past the plateau point
        self.declare_parameter('clue8_speed', 0.3)          # m/s toward clue 8 once it covers clue8_near_area (it stops ~1.4 m away)
        self.declare_parameter('clue8_far_speed', 0.5)      # m/s while it covers less than clue8_near_area
        self.declare_parameter('clue8_near_area', 0.012)    # board fraction of the front image (slow down from here)
        self.declare_parameter('clue8_lead', 0.5)           # m, furthest the moving point gets ahead of the drone
        # Stop once it's big enough to read reliably: 1.6% of the 1280 x 960 front
        # image (letters ~12 px), about where the plateau is reached. Look-alike
        # test words: at 1.2 - 1.3% D0O8B QO read right only sometimes (QQQ once),
        # at 0.8 - 1.1% as D0O8B QOQ. (At 720 x 480, 2% was tried: O0DQ read as O0QQ)
        self.declare_parameter('clue8_stop_area', 0.016)    # board fraction of the front image to stop at
        self.declare_parameter('clue8_dwell', 1.5)          # s held in front of it (~7 views for the reader)
        # Clue 8 is readable from ~2 m: during the cross, once at cruise height and
        # it covers clue8_stop_area, read it there instead of flying on to the
        # plateau (nothing else that high and facing east is near enough to look
        # that big)
        self.declare_parameter('clue8_in_cross', True)
        self.declare_parameter('clue8_timeout', 30.0)       # s before giving up (after any spin)
        # Not in view on reaching the plateau (the drone is often off its
        # estimate, usually south, so the board is clockwise of west): look
        # around in steps - turn quickly to each of these headings (deg
        # clockwise of west; 30 = half the camera's view) and hold it
        # clue8_look_time with the optical flow working again, until it's seen.
        # (A slow continuous spin broke the high optical flow, whose 0.4 s
        # baseline can't take the image rotating: the drone drifted 2.5 m.)
        # Clue 8 faces east, so it can only be seen looking roughly west
        self.declare_parameter('clue8_spin', True)
        self.declare_parameter('clue8_look_deg', [30.0, 60.0, -30.0, -60.0])
        self.declare_parameter('clue8_look_time', 1.0)      # s at each heading
        self.declare_parameter('clue8_steer_rate', 0.18)    # rad/s turning toward it (keeps the flow working)
        self.declare_parameter('clue8_spin_min_area', 0.004)  # board fraction; clue 8 from the plateau is >= ~0.4%
        # Clue 6 visit (see the module docstring)
        self.declare_parameter('visit_clue6', True)
        self.declare_parameter('clue6_wall_distance', 1.04)  # m from the south wall = the board's line (y -1.71)
        self.declare_parameter('clue6_speed', 0.5)          # m/s along the line (it stops ~2 m short of the board)
        self.declare_parameter('clue6_step_speed', 0.2)     # m/s east while still stepping out onto the line
        # 1.2% of the 1280 x 960 front image: letters ~10.5 px (the same as clue 8's stop)
        self.declare_parameter('clue6_stop_area', 0.012)    # board fraction of the front image to stop at
        self.declare_parameter('clue6_dwell', 1.5)          # s held in front of the board
        self.declare_parameter('clue6_timeout', 25.0)       # s on the line before giving up
        # Clue 5 (x -0.83, facing the south wall, 0.4 - 0.8 m in from the drone's
        # line): passing it 0.4 m from the wall and 0.35 m up, a board close to
        # the line is too low in the left camera's view to be seen at all (it
        # was missed whenever it was < ~0.62 m away). Closer to the wall and
        # lower, it's seen and read (rendered, both extreme positions)
        self.declare_parameter('clue5_zone', [-3.5, 0.2])   # x (estimate) range ridden this way (starts early: the estimate can lag ~1.5 m here)
        self.declare_parameter('clue5_wall_distance', 0.32)  # m
        self.declare_parameter('clue5_altitude', 0.25)      # m (board tops 0.20, the truck 0.08)
        self.declare_parameter('clue6_clear_distance', 0.6)  # m further after reading clue 5 (past its trees)
        self.declare_parameter('clue6_fallback_x', 2.5)     # m (dead-reckoned), step out here if clue 5 is missed
        # The river under the south wall line (down camera): where it starts, x
        # there, and how much of the middle of the down image must be water
        self.declare_parameter('river_trigger', True)
        # (Rendered: the middle third passes 40% water at x 0.28; 0.2 s later the
        # drone is at ~0.35 - 0.45)
        self.declare_parameter('river_start_x', 0.42)       # m, x when the river is confirmed below
        self.declare_parameter('river_fraction', 0.4)       # of the middle third of the down image
        self.declare_parameter('river_confirm_time', 0.2)   # s it must stay seen
        self.declare_parameter('clue_wait', 5.0)            # s to wait for clue_finder before stopping the timer
        # Stuck watchdog: no movement (0.15 m), climb (0.08 m) or turn (0.15 rad)
        # for watchdog_time in a state that should be making progress -> RECOVER:
        # move recover_distance away from whatever it is pushing against, then
        # resume. After max_recoveries in one state, skip that state instead
        # (except a wall ride, which always resumes)
        self.declare_parameter('watchdog_time', 8.0)        # s
        self.declare_parameter('lifted_margin', 0.12)       # m above the target height: lifted (see ride)
        self.declare_parameter('recover_distance', 0.4)     # m
        self.declare_parameter('recover_time', 4.0)         # s, longest a recovery move takes
        self.declare_parameter('max_recoveries', 2)
        self.declare_parameter('max_ride_recoveries', 4)    # on one wall, then treat the wall as done

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.team_id = p('team_id')
        self.team_password = p('team_password')
        self.mass = float(p('drone_mass'))
        self.down_fov = math.radians(float(p('down_camera_fov_deg')))
        self.ride_altitude = float(p('ride_altitude'))
        self.wall_distance = float(p('wall_distance'))
        self.corner_distance = float(p('corner_distance'))
        self.cruise_speed = float(p('cruise_speed'))
        self.fast_speed = max(self.cruise_speed, float(p('fast_speed')))
        self.board_slow_time = float(p('board_slow_time'))
        self.east_wall_speed = float(p('east_wall_speed'))
        self.on_line_tolerance = float(p('on_line_tolerance'))
        self.turn_ride_yaw = float(p('turn_ride_yaw'))
        self.turn_yaw_rate = float(p('turn_yaw_rate'))
        self.board_seen_time = None
        self.corner_gate = float(p('corner_gate'))
        self.max_wall_range = float(p('max_wall_range'))
        self.wall_search_speed = float(p('wall_search_speed'))
        self.wall_kp = float(p('wall_kp'))
        self.wall_kd = float(p('wall_kd'))
        self.speed_kp = float(p('speed_kp'))
        self.approach_gain = float(p('approach_gain'))
        self.position_kp = float(p('position_kp'))
        self.position_kd = float(p('position_kd'))
        self.max_horizontal_accel = float(p('max_horizontal_accel'))
        self.disturbance_tau = float(p('disturbance_tau'))
        self.max_disturbance = float(p('max_disturbance'))
        self.max_vertical_accel = float(p('max_vertical_accel'))
        self.max_climb_rate = float(p('max_climb_rate'))
        self.yaw_kp = float(p('yaw_kp'))
        self.max_yaw_rate = float(p('max_yaw_rate'))
        self.fast_turn_states = ('TURN',)   # turned at turn_yaw_rate (subclasses add theirs)
        self.takeoff_turn_altitude = float(p('takeoff_turn_altitude'))
        self.takeoff_yaw_rate = float(p('takeoff_yaw_rate'))
        self.takeoff_ride_yaw = float(p('takeoff_ride_yaw'))
        self.takeoff_turning = False
        self.ground_altitude = None     # altimeter on the ground before takeoff
        self.wall_yaw_gain = float(p('wall_yaw_gain'))
        self.flow_gain = float(p('flow_gain'))
        self.flow_max_yaw_rate = float(p('flow_max_yaw_rate'))
        self.flow_max_vertical_speed = float(p('flow_max_vertical_speed'))
        self.flow_crop = float(p('flow_crop'))
        self.flow_min_texture = float(p('flow_min_texture'))
        self.flow_min_isotropy = float(p('flow_min_isotropy'))
        self.sensor_timeout = float(p('sensor_timeout'))
        self.contact_decay_tau = float(p('contact_decay_tau'))
        self.tunnel_wall_distance = float(p('tunnel_wall_distance'))
        self.tunnel_altitude = float(p('tunnel_altitude'))
        self.tunnel_speed = float(p('tunnel_speed'))
        self.tunnel_touch_time = float(p('tunnel_touch_time'))
        self.tunnel_touch_x = float(p('tunnel_touch_x'))
        self.tunnel_timeout = float(p('tunnel_timeout'))
        self.tunnel_touch = bool(p('tunnel_touch'))
        self.lifted_margin = float(p('lifted_margin'))
        self.clue7_speed = float(p('clue7_speed'))
        self.clue7_stop_area = float(p('clue7_stop_area'))
        self.clue7_dwell = float(p('clue7_dwell'))
        self.clue7_max_travel = float(p('clue7_max_travel'))
        self.clue7_since = None          # when the stop at clue 7 began
        self.cruise_altitude = float(p('cruise_altitude'))
        self.high_climb_rate = float(p('high_climb_rate'))
        self.low_climb_rate = float(p('low_climb_rate'))
        self.back_off_climb_distance = float(p('back_off_climb_distance'))
        self.flow_max_high_vertical_speed = float(p('flow_max_high_vertical_speed'))
        self.plateau = (float(p('plateau_x')), float(p('plateau_y')))
        self.cross_speed = float(p('cross_speed'))
        self.cross_climb_altitude = min(float(p('cross_climb_altitude')), self.cruise_altitude - 0.05)
        self.plateau_edge_x = float(p('plateau_edge_x'))
        self.plateau_confirm_time = float(p('plateau_confirm_time'))
        self.cross_overshoot = float(p('cross_overshoot'))
        self.plateau_under_since = None
        self.front_blocked = False
        self.cross_k = 0.0
        self.agl_floor = float(p('agl_floor'))
        self.plateau_range = float(p('plateau_range'))
        self.clue8_speed = float(p('clue8_speed'))
        self.clue8_far_speed = float(p('clue8_far_speed'))
        self.clue8_near_area = float(p('clue8_near_area'))
        self.clue8_lead = float(p('clue8_lead'))
        self.clue8_point = None
        self.clue8_stop_area = float(p('clue8_stop_area'))
        self.clue8_dwell = float(p('clue8_dwell'))
        self.clue8_in_cross = bool(p('clue8_in_cross'))
        self.clue8_timeout = float(p('clue8_timeout'))
        self.clue8_spin = bool(p('clue8_spin'))
        self.clue8_look = [math.radians(a) for a in p('clue8_look_deg')]
        self.clue8_look_time = float(p('clue8_look_time'))
        self.clue8_steer_rate = float(p('clue8_steer_rate'))
        self.clue8_spin_min_area = float(p('clue8_spin_min_area'))
        self.clue8_spin_phase = None     # None (not looking around), else the index into clue8_look
        self.clue8_look_since = None     # when the current look heading was reached
        self.clue8_yaw = math.pi
        self.clue8_search_start = 0.0
        self.visit_clue6 = bool(p('visit_clue6'))
        self.clue6_wall_distance = float(p('clue6_wall_distance'))
        self.clue6_speed = float(p('clue6_speed'))
        self.clue6_step_speed = float(p('clue6_step_speed'))
        self.clue6_stop_area = float(p('clue6_stop_area'))
        self.clue6_dwell = float(p('clue6_dwell'))
        self.clue6_timeout = float(p('clue6_timeout'))
        self.clue6_clear_distance = float(p('clue6_clear_distance'))
        self.clue6_fallback_x = float(p('clue6_fallback_x'))
        self.clue5_zone = [float(v) for v in p('clue5_zone')]
        self.clue5_wall_distance = float(p('clue5_wall_distance'))
        self.clue5_altitude = float(p('clue5_altitude'))
        self.river_trigger = bool(p('river_trigger'))
        self.river_start_x = float(p('river_start_x'))
        self.river_fraction = float(p('river_fraction'))
        self.river_confirm_time = float(p('river_confirm_time'))
        self.river_since = None         # sim time the river was first seen (continuously)
        self.river_reached = False
        self.clue_wait = float(p('clue_wait'))
        self.watchdog_time = float(p('watchdog_time'))
        self.recover_distance = float(p('recover_distance'))
        self.recover_time = float(p('recover_time'))
        self.max_recoveries = int(p('max_recoveries'))
        self.max_ride_recoveries = int(p('max_ride_recoveries'))

        # Small integral limit: gravity is already cancelled by the plugin, the
        # integral only trims small biases (a big one winds up if the drone is
        # ever held down, then overshoots above the 0.5 m walls)
        self.altitude_pid = PID(float(p('altitude_kp')), float(p('altitude_ki')),
                                float(p('altitude_kd')), integral_limit=0.4)
        self.velocity_estimator = None
        self.bridge = CvBridge()

        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 1)
        self.score_pub = self.create_publisher(String, '/score_tracker', 1)
        self.pose_pub = self.create_publisher(PoseStamped, 'drone/pose_estimate', 1)
        # Every optical flow result, for checking its accuracy (stamp = the
        # image's): linear x/y = forward/left m/s (NaN = no measurement),
        # linear.z = height used; angular.x = 0 none, 1 rejected (turning /
        # climbing), 2 used, 3 used across a lone edge only; angular.y = 1 if
        # the high (0.4 s baseline) estimator
        self.state_pub = self.create_publisher(String, 'drone/state', 10)
        self.status_pub = self.create_publisher(String, 'drone/status', 1)
        self.create_subscription(Clock, '/clock', self.clock_callback, 1)
        self.create_subscription(Imu, 'imu', self.imu_callback, 50)
        self.create_subscription(Altimeter, 'altimeter', self.altimeter_callback, 1)
        self.create_subscription(Image, 'down_depth', self.down_range_callback, 1)
        self.create_subscription(Image, 'right_depth', self.right_range_callback, 1)
        self.create_subscription(Image, 'front_depth', self.front_range_callback, 1)
        self.create_subscription(Image, 'down_camera/image_raw', self.down_image_callback, 1)
        self.create_subscription(Empty, 'drone/clues_flushed', self.clues_flushed_callback, 1)
        self.create_subscription(PointStamped, 'drone/board_bearing', self.board_bearing_callback, 10)
        self.create_subscription(String, 'drone/board_identified', self.board_identified_callback, 10)

        self.sim_time = None
        self.state = 'WAIT_CLOCK'
        self.state_start_time = None
        self.last_control_time = None

        # Height
        self.altitude = None
        self.vertical_speed = 0.0
        self.ground_level = None
        self.range_height = None
        self.range_time = None
        self.altitude_setpoint = 0.0

        # Walls
        self.wall = None            # (distance from the drone centre, angle), latest good fit
        self.wall_time = None
        self.front = None           # distance from the drone centre to the wall ahead
        self.front_time = None

        # Dead-reckoned state in the course frame (from the known start pose)
        self.x, self.y, self.yaw = START
        self.vx = self.vy = 0.0
        self.yaw_rate = 0.0
        self.last_imu_time = None
        self.imu_gaps = 0
        # Wind / disturbance observer (level body frame, m/s^2)
        self.command_accel = (0.0, 0.0)
        self.disturbance = (0.0, 0.0)
        # Stuck watchdog
        self.control_accel_avg = (0.0, 0.0)  # controller's push (body frame, before the wind cancel), 1 s average
        self.progress_anchor = None          # (x, y, altitude, yaw, time) of the last progress
        self.recover_from = None             # state to resume after RECOVER
        self.watched_states = WATCHED_STATES  # states the stuck watchdog checks (a subclass adds its own)
        self.wall_on_left = False            # which side self.wall is measured on (the second drone: left)
        self.recover_state_start = None      # that state's start time (its timeouts keep counting)
        self.recover_point = None
        self.recover_yaw = 0.0
        self.recoveries = 0                  # recoveries in the current state

        self.stop_pending_since = None   # sim time DONE was reached, timer not stopped yet
        # Clue 6 visit: pending -> line (step out, fly east) -> hold -> done
        self.clue6_phase = 'pending' if self.visit_clue6 else 'done'
        self.clue6_since = None
        self.clue5_read_x = None         # x estimate when clue 5 was read
        self.front_board_area = 0.0      # latest front-camera board size (fraction of the image)
        self.front_board_bearing = 0.0   # rad, positive = right of the image centre
        self.front_board_time = None
        # Tunnel and clue 8
        self.altitude_target = self.ride_altitude
        self.touch_since = None
        self.stall_since = None
        self.stall_front = None          # front range when the stall check last saw it shrink
        self.cross_start = None
        self.back_off_from = None
        self.cross_since = None
        self.plateau_seen = False
        self.plateau_since = None       # over the plateau (continuously) since, during the clue 8 approach
        self.off_edge_since = None
        self.legs = len(LEGS)
        self.last_flow = None            # (forward, left) m/s, last optical-flow measurement used
        self.flow_stats = [0, 0, 0, 0]      # down frames / flow measured / flow used / used across an edge only

        # Route progress
        self.leg = 0
        self.leg_start = (self.x, self.y)
        self.hold_point = (self.x, self.y)
        self.target_yaw = self.yaw
        self.settled_time = None

        self.create_timer(0.05, self.control_loop)  # 20 Hz
        self.create_timer(0.2, self.publish_status)
        self.get_logger().info('Drone wall ride started, waiting for /clock...')

    # ---------------------------------------------------------------- sensors

    def clock_callback(self, msg):
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9

    def fresh(self, stamp):
        return (stamp is not None and self.sim_time is not None
                and self.sim_time - stamp <= self.sensor_timeout)

    def altimeter_callback(self, msg):
        if self.ground_level is None:
            self.ground_level = msg.vertical_position
        self.altitude = msg.vertical_position - self.ground_level
        self.vertical_speed = msg.vertical_velocity

    def down_range_callback(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        valid = depth[np.isfinite(depth)]
        if valid.size:
            self.range_height = float(np.median(valid))
            self.range_time = self.sim_time

    def height_above_ground(self):
        return self.range_height if self.fresh(self.range_time) else self.altitude

    def right_range_callback(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        fit = fit_wall(depth, RIGHT_RANGE_FOV, self.max_wall_range)
        if fit is None:
            # Closer than the sensor's 0.1 m near clip reads as -inf
            if np.mean(np.isneginf(depth)) > 0.25:
                self.wall = (0.1 - RIGHT_RANGE_Y, 0.0)
                self.wall_time = self.sim_time
            return
        distance, angle = fit
        self.wall = (distance - RIGHT_RANGE_Y * math.cos(angle), angle)
        self.wall_time = self.sim_time
        # The wall's direction is known, so its angle gives the drone's heading
        if self.state == 'RIDE':
            measured_yaw = LEGS[self.leg][1] + angle
            error = wrap(measured_yaw - self.yaw)
            if abs(error) < 0.3:
                self.yaw = wrap(self.yaw + self.wall_yaw_gain * error)

    def front_range_callback(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        # Top rows look slightly up (the bottom row can hit the ground far ahead),
        # central columns only
        w = depth.shape[1]
        patch = depth[: max(1, depth.shape[0] // 2), w // 4: w - w // 4]
        valid = patch[np.isfinite(patch) & (patch > 0.1)]
        if np.mean(np.isneginf(patch)) > 0.25 or (self.front_blocked and not valid.size):
            # Closer than the 0.1 m near clip (reads as -inf), not "nothing ahead".
            # Pressed against a wall the sensor (ahead of the frame) can end up
            # inside it and see nothing at all: after a close reading, "nothing"
            # is still "touching" until a real reading comes back
            self.front = 0.1 + FRONT_RANGE_X
            self.front_time = self.sim_time
            self.front_blocked = True
        elif valid.size:
            self.front = float(np.median(valid)) + FRONT_RANGE_X
            self.front_time = self.sim_time
            self.front_blocked = self.front < 0.35
        else:
            self.front_blocked = False

    def in_contact(self, margin=0.22):
        """A range sensor says the drone's frame (0.15 m half width) is at a wall."""
        return ((self.fresh(self.wall_time) and self.wall[0] < margin)
                or (self.fresh(self.front_time) and self.front < margin + 0.05))

    def flying(self):
        h = self.height_above_ground()
        return h is not None and h > 0.05 and self.state not in ('WAIT_CLOCK', 'REGISTER_DELAY')

    def imu_callback(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        dt = 0.0 if self.last_imu_time is None else stamp - self.last_imu_time
        self.last_imu_time = stamp
        if dt <= 0.0 or dt > 0.5:
            return
        if dt > 0.02:
            self.imu_gaps += 1  # missed samples (100 Hz IMU); the step still integrates dt
        self.yaw_rate = msg.angular_velocity.z
        ax, ay = level_acceleration(msg)  # gravity leak from tilt removed
        # During the takeoff, track motion and wind from the start: the takeoff
        # commands no horizontal force until it's off the ground (so on the
        # ground the IMU reads ~0 and the wind estimate learns ~0), and the
        # moment it lifts, the wind pushes it (up to ~1 m/s^2 seen at 1 - 6 cm
        # up: ignored, that carried the drone 0.6 m, once into the second drone)
        taking_off = self.state == 'TAKEOFF'
        if not self.flying() and not taking_off:
            self.vx = self.vy = 0.0
            self.disturbance = (0.0, 0.0)
            return
        if taking_off and (self.altitude is None or self.altitude < 0.15):
            ax, ay = clamp(ax, 3.0), clamp(ay, 3.0)   # a gust's size: a liftoff jolt isn't motion
        # Disturbance observer: what accelerated the drone that we didn't command
        # (wind, mostly), in the level body frame
        if not taking_off and (self.altitude is None or self.altitude < 0.15):
            # Still near the ground (ground contact is not wind)
            self.disturbance = tuple(0.9 * d for d in self.disturbance)
            self.yaw = wrap(self.yaw + self.yaw_rate * dt)
            if self.ground_altitude is None or self.altitude is None or self.altitude < self.ground_altitude + 0.04:
                # On the ground: not moving
                self.vx = self.vy = 0.0
                return
            # Just off the ground: a gust can carry the drone off here (it once
            # took it 0.6 m in 0.7 s, past the second drone), so track the
            # motion - but the liftoff jolt is not motion (integrated in full it
            # read as up to 1 m/s and the drone "corrected" it into a wall): cap
            # what's integrated at a gust's size
            ax, ay = clamp(ax, 3.0), clamp(ay, 3.0)
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            self.vx += (c * ax - s * ay) * dt
            self.vy += (s * ax + c * ay) * dt
            self.x += self.vx * dt
            self.y += self.vy * dt
            return
        elif self.in_contact():
            # Touching a wall: the contact force is not wind, so don't learn from
            # it (that would push harder into the wall). Fade the estimate out
            # rather than freezing it - frozen at a saturated value it pinned the
            # drone against the wall
            fade = max(0.0, 1.0 - dt / self.contact_decay_tau)
            self.disturbance = tuple(fade * d for d in self.disturbance)
        elif self.disturbance_tau > 0.0:
            a = min(1.0, dt / self.disturbance_tau)
            self.disturbance = tuple(
                clamp(d + a * ((m - c) - d), self.max_disturbance)
                for d, m, c in zip(self.disturbance, (ax, ay), self.command_accel))
        self.yaw = wrap(self.yaw + self.yaw_rate * dt)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.vx += (c * ax - s * ay) * dt
        self.vy += (s * ax + c * ay) * dt
        self.x += self.vx * dt
        self.y += self.vy * dt

    def down_image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.watch_for_river(frame)
        if self.velocity_estimator is None:
            # Low: consecutive frames, centre crop (keeps the wall beside the drone out)
            self.velocity_estimator = GroundVelocityEstimator(
                self.down_fov, frame.shape[1], smoothing=0.3,
                crop_fraction=self.flow_crop, min_texture=self.flow_min_texture,
                min_isotropy=self.flow_min_isotropy)
            # High (over 1 m): the ground moves well under a pixel per frame, so use
            # the whole image at full resolution and a 0.4 s baseline
            self.high_velocity_estimator = GroundVelocityEstimator(
                self.down_fov, frame.shape[1], smoothing=0.3, crop_fraction=1.0,
                min_texture=self.flow_min_texture, downscale=1.0, baseline=0.4)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        h = self.height_above_ground()
        if not self.flying() or h is None:
            self.velocity_estimator.reset()
            self.high_velocity_estimator.reset()
            return
        if h > 1.0:
            self.velocity_estimator.reset()
            estimator = self.high_velocity_estimator
        else:
            self.high_velocity_estimator.reset()
            estimator = self.velocity_estimator
        velocity = estimator.update(frame, stamp, h + DOWN_CAMERA_HEIGHT_OFFSET)
        # Flow diagnostics: frames seen / with a measurement / used (logged by drone 2)
        self.flow_stats[0] += 1
        if velocity is not None:
            self.flow_stats[1] += 1
        # Climbing zooms the image. High up, over the 0.4 s baseline a gentle climb
        # (0.2 m/s) zooms it only a few %, so the flow is still used then.
        max_vertical = self.flow_max_high_vertical_speed if h > 1.0 else self.flow_max_vertical_speed
        if (velocity is None or abs(self.yaw_rate) > self.flow_max_yaw_rate
                or abs(self.vertical_speed) > max_vertical):
            return
        forward, left = velocity
        self.flow_stats[2] += 1
        self.last_flow = (forward, left)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        if estimator.constraint is None:
            self.vx += self.flow_gain * ((c * forward - s * left) - self.vx)
            self.vy += self.flow_gain * ((s * forward + c * left) - self.vy)
        else:
            # Lone straight edge: correct only the velocity across it
            cf, cl = estimator.constraint
            ux, uy = c * cf - s * cl, s * cf + c * cl      # that direction, course frame
            error = (forward * cf + left * cl) - (self.vx * ux + self.vy * uy)
            self.vx += self.flow_gain * error * ux
            self.vy += self.flow_gain * error * uy
            self.flow_stats[3] += 1

    def watch_for_river(self, frame):
        """Riding the south wall toward clue 6: has the down camera reached the
        river? Its water is pale grey-blue (hue ~120 - 135, little colour,
        fairly bright) - unlike the grass, the dark road and the white lines.
        Only the middle third of the image counts (the camera sees ~1 m around
        it), so it fires about over the river's edge."""
        if (not self.river_trigger or self.river_reached or self.leg != 0 or self.state != 'RIDE'
                or self.clue6_phase != 'pending'):
            self.river_since = None
            return
        h, w = frame.shape[:2]
        middle = cv2.cvtColor(frame[h // 3: 2 * h // 3, w // 3: 2 * w // 3], cv2.COLOR_BGR2HSV)
        water = cv2.inRange(middle, np.array([110, 10, 110]), np.array([150, 80, 220]))
        if np.count_nonzero(water) < self.river_fraction * water.size:
            self.river_since = None
            return
        if self.river_since is None:
            self.river_since = self.sim_time
        elif self.sim_time - self.river_since >= self.river_confirm_time:
            self.river_reached = True
            self.get_logger().info(f'River below (estimate x {self.x:+.2f}) - x reset to its edge, '
                                   f'{self.river_start_x:+.2f}')
            self.x = self.river_start_x

    # ---------------------------------------------------------------- control

    def send_score(self, location, prediction):
        msg = String()
        msg.data = f'{self.team_id},{self.team_password},{location},{prediction}'
        self.score_pub.publish(msg)
        self.get_logger().info(f'Sent to /score_tracker: {msg.data}')

    def stop_timer(self):
        if self.stop_pending_since is not None:
            self.stop_pending_since = None
            self.send_score(-1, 'NA')  # stop the timer

    def board_bearing_callback(self, msg):
        # Any camera seeing a board (even far away) slows the ride so it gets read
        self.board_seen_time = self.sim_time
        # Front camera: how big the board ahead looks (stops the clue 6 approach)
        if msg.header.frame_id == 'front':
            self.front_board_area = msg.point.y
            self.front_board_bearing = msg.point.x
            self.front_board_time = self.sim_time

    def board_identified_callback(self, msg):
        # "camera,location,TYPE,VALUE" from clue_finder
        parts = msg.data.split(',')
        # Only the left camera's read: it sees clue 5 as the drone passes it. (The
        # 1280 x 960 front camera can read it ~2 m before - stepping out to clue
        # 6's line from there runs into clue 5's board and trees)
        if (len(parts) >= 2 and parts[0] == 'left' and parts[1] == '5' and self.state == 'RIDE'
                and self.leg == 0 and self.clue5_read_x is None):
            self.clue5_read_x = self.x
            self.get_logger().info('Clue 5 read - clue 6 next')

    def clues_flushed_callback(self, _msg):
        # clue_finder has read and submitted the boards still in view
        if self.state == 'DONE':
            self.stop_timer()

    def publish_status(self):
        # State for clue_finder (it only looks for boards while riding), and a
        # status line for its camera window
        msg = String()
        msg.data = self.state
        self.state_pub.publish(msg)
        wall = f'wall {self.wall[0]:.2f} m' if self.fresh(self.wall_time) else 'wall -'
        front = f'front {self.front:.2f} m' if self.fresh(self.front_time) else 'front -'
        leg = LEGS[self.leg][0] if self.state == 'RIDE' else ''
        msg = String()
        msg.data = (f'{self.state} {leg}  est x {self.x:+.2f} y {self.y:+.2f} '
                    f'yaw {math.degrees(self.yaw):+.0f}  {wall}  {front}')
        self.status_pub.publish(msg)

    def set_state(self, state, resume=False):
        if state != 'RECOVER' and not resume:
            self.recoveries = 0
        self.progress_anchor = None
        self.state = state
        msg = String()
        msg.data = state
        self.state_pub.publish(msg)
        self.state_start_time = self.sim_time
        self.settled_time = None
        self.get_logger().info(f'State -> {state} (estimate x {self.x:+.2f} y {self.y:+.2f} '
                               f'yaw {math.degrees(self.yaw):+.0f} deg)')

    def body_velocity(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * self.vx + s * self.vy, -s * self.vx + c * self.vy

    def publish(self, a_forward, a_left, yaw_target, dt):
        """Body-frame horizontal acceleration, altitude hold and yaw P -> /cmd_vel."""
        norm = math.hypot(a_forward, a_left)
        if norm > self.max_horizontal_accel:
            a_forward *= self.max_horizontal_accel / norm
            a_left *= self.max_horizontal_accel / norm
        # Average push the controller asks for (the stuck watchdog backs away from it)
        k = min(1.0, dt / 1.0)
        self.control_accel_avg = (self.control_accel_avg[0] + k * (a_forward - self.control_accel_avg[0]),
                                  self.control_accel_avg[1] + k * (a_left - self.control_accel_avg[1]))
        # Cancel the measured push (wind)
        a_forward -= self.disturbance[0]
        a_left -= self.disturbance[1]
        self.command_accel = (a_forward, a_left)
        if self.state in ('BACK_OFF', 'CLIMB', 'CROSS'):
            rate = self.low_climb_rate if self.altitude < self.cross_climb_altitude else self.high_climb_rate
        else:
            rate = self.max_climb_rate
        self.altitude_setpoint += clamp(self.altitude_target - self.altitude_setpoint, rate * dt)
        # High up, never get closer to the ground than agl_floor (downward range)
        if (self.high() and self.fresh(self.range_time)
                and self.range_height < self.agl_floor):
            self.altitude_setpoint = max(self.altitude_setpoint,
                                         self.altitude + self.agl_floor - self.range_height)
        a_up = clamp(self.altitude_pid.update(self.altitude_setpoint - self.altitude, dt),
                     self.max_vertical_accel)
        twist = Twist()
        twist.linear.x = self.mass * a_forward
        twist.linear.y = self.mass * a_left
        twist.linear.z = self.mass * a_up
        yaw_rate = (self.takeoff_yaw_rate if self.state == 'TAKEOFF'
                    else self.turn_yaw_rate if self.state in self.fast_turn_states
                    else self.clue8_steer_rate if self.state == 'CLUE8' and self.clue8_spin_phase is None
                    else self.max_yaw_rate)
        twist.angular.z = clamp(self.yaw_kp * wrap(yaw_target - self.yaw), yaw_rate)
        self.cmd_pub.publish(twist)

    def high(self):
        """Flying high (over the plateau, or recovering there)."""
        return self.state in HIGH_STATES or (self.state == 'RECOVER' and self.recover_from in HIGH_STATES)

    def hold(self, point, yaw_target, dt):
        """Hold a dead-reckoned course-frame point."""
        ex, ey = point[0] - self.x, point[1] - self.y
        ax = self.position_kp * ex - self.position_kd * self.vx
        ay = self.position_kp * ey - self.position_kd * self.vy
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.publish(c * ax + s * ay, -s * ax + c * ay, yaw_target, dt)

    def settled(self, condition, duration=1.0):
        """True once `condition` has held for `duration` seconds."""
        if not condition:
            self.settled_time = None
            return False
        if self.settled_time is None:
            self.settled_time = self.sim_time
        return self.sim_time - self.settled_time >= duration

    def ride(self, dt):
        """Ride the wall on the right; returns True at the corner."""
        name, heading, length = LEGS[self.leg]
        v_forward, v_left = self.body_velocity()

        # Clue 6 visit (south wall only): after clue 5, step out onto the board's
        # line and fly east until the front camera sees it big enough; hold; back
        visiting = False
        wall_target = self.wall_distance
        if self.leg == 0 and self.state == 'RIDE' and self.clue6_phase != 'done':
            # Trees stand on clue 6's line just past clue 5 (x -2 .. 0.2), so go a
            # little further before stepping out (a short distance: drift is small)
            past_clue5 = (self.clue5_read_x is not None
                          and self.x - self.clue5_read_x > self.clue6_clear_distance)
            if self.clue6_phase == 'pending' and (past_clue5 or self.river_reached
                                                  or self.x > self.clue6_fallback_x):
                self.clue6_phase = 'line'
                self.clue6_since = self.sim_time
                self.get_logger().info('Clue 6: stepping out onto its line '
                                       + ('(past clue 5)' if past_clue5 else
                                          '(over the river)' if self.river_reached else
                                          f'(clue 5 not read - estimate x {self.x:+.2f})'))
            if self.clue6_phase in ('line', 'hold'):
                visiting = True
                wall_target = self.clue6_wall_distance

        # Past clue 5: closer to the wall and lower (until just past where it's read)
        in_zone = False
        if self.leg == 0 and self.state == 'RIDE':
            in_zone = (not visiting and self.clue5_zone[0] <= self.x <= self.clue5_zone[1]
                       and (self.clue5_read_x is None or self.x < self.clue5_read_x + 0.3))
            if in_zone:
                wall_target = self.clue5_wall_distance
            self.altitude_target = self.clue5_altitude if in_zone else self.ride_altitude

        if self.leg == 2:
            wall_target = self.tunnel_wall_distance

        # Lifted above the walls (0.5 m) with the wall out of sight: don't search
        # toward it - that flies over it, and it once ended up sitting on top of
        # the south wall for minutes (a 3.4 s controller stall under heavy disk
        # load let it float up to 0.75 m). Move away from the wall side and hold
        # still along it until back down at the ride height, where the wall is
        # seen again. (Normally the height is within ~0.04 m of its setpoint,
        # which ramps toward the target, e.g. down to clue 5's height.)
        lifted = (not self.fresh(self.wall_time) and self.altitude is not None
                  and self.altitude > self.altitude_setpoint + self.lifted_margin)
        # Sideways: hold the distance to the wall (it grows when moving left)
        if lifted:
            a_left = -self.wall_kd * (v_left - self.wall_search_speed)
        elif self.fresh(self.wall_time):
            a_left = -self.wall_kp * (self.wall[0] - wall_target) - self.wall_kd * v_left
        else:
            # Lost the wall (too far away, or a tree in the way): the wall is
            # always on the right, so drift right slowly until it's seen again
            a_left = -self.wall_kd * (v_left + self.wall_search_speed)

        # Along the wall: fast on empty stretches, cruise speed while a clue board
        # is in view (so every board gets plenty of readable frames), then stop
        # at the wall ahead once most of this wall's length has been covered
        travelled = math.hypot(self.x - self.leg_start[0], self.y - self.leg_start[1])
        board_near = (self.board_seen_time is not None
                      and self.sim_time - self.board_seen_time < self.board_slow_time)
        # Only fast once on the line (a leg starts close to the wall after the
        # turn, and after clue 6 the drone is still moving back to it)
        on_line = self.fresh(self.wall_time) and abs(self.wall[0] - wall_target) < self.on_line_tolerance
        if in_zone:
            # Fast past clue 5 only once really on its line and down at its
            # height - riding fast while still getting there, the drone once
            # passed it 0.41 m from the wall and too high to see it
            on_line = (self.fresh(self.wall_time) and abs(self.wall[0] - wall_target) < 0.08
                       and self.altitude is not None and abs(self.altitude - self.clue5_altitude) < 0.04)
        # No boards left to read: the east wall, and the south wall after clue 6
        # (moving back to the wall diagonally at fast_speed, then full speed)
        boards_done = self.leg == 1 or (self.leg == 0 and self.clue6_phase == 'done')
        if boards_done:
            speed = self.east_wall_speed if on_line else self.fast_speed if self.leg == 0 else self.cruise_speed
        else:
            speed = self.fast_speed if on_line and not board_near else self.cruise_speed
        corner_seen = travelled > self.corner_gate * length and self.fresh(self.front_time)
        error = 0.0
        if corner_seen:
            error = self.front - self.corner_distance
            speed = clamp(self.approach_gain * error, speed)
        if self.leg == 2 and self.state == 'RIDE' and not self.tunnel_touch:
            # West along the north wall until clue 7 is big in the front camera
            # (or far enough along), stop and hold so it's read close up
            corner_seen = False
            seen = (self.front_board_time is not None and self.sim_time - self.front_board_time < 0.3
                    and self.front_board_area >= self.clue7_stop_area)
            too_far = travelled > self.clue7_max_travel or (self.fresh(self.front_time) and self.front < 0.8)
            if self.clue7_since is None and (seen or too_far):
                self.clue7_since = self.sim_time
                if seen:
                    self.get_logger().info(f'Clue 7: in front of it ({self.front_board_area * 100:.1f}% of the '
                                           f'front image, travelled {travelled:.2f} m), holding {self.clue7_dwell:.1f} s')
                else:
                    self.get_logger().warn(f'Clue 7: not big in view by {travelled:.2f} m along the north wall '
                                           f'- holding here anyway')
            if self.clue7_since is None:
                a_forward = self.speed_kp * (self.clue7_speed - v_forward)
            else:
                a_forward = -self.position_kd * v_forward   # hold still
            self.publish(a_forward, a_left, heading, dt)
            self.get_logger().info(f'{name}: travelled {travelled:.2f} m, v fwd {v_forward:+.2f}, front board '
                                   f'{self.front_board_area * 100 if self.front_board_time else 0:.1f}%',
                                   throttle_duration_sec=1.0)
            return self.clue7_since is not None and self.sim_time - self.clue7_since >= self.clue7_dwell
        if self.leg == 2 and self.state == 'RIDE':
            # To the tunnel: slow down close to it, then push gently against it
            corner_seen = False
            near = self.fresh(self.front_time) and self.front < 0.6
            touching = self.fresh(self.front_time) and self.front <= 0.27   # within the 0.1 m near clip
            # Riding into the middle of the tunnel mouth, the front sensor can
            # look through the opening while the frame is against the arch: a
            # stall is a touch too. Stalled = pushed forward but the front range
            # hasn't shrunk for 1.5 s (the velocity estimate drifts while pinned,
            # the range to whatever is ahead doesn't)
            front_now = self.front if self.fresh(self.front_time) else None
            if (front_now is None or travelled < 1.0 or self.touch_since is not None
                    or self.stall_front is None or front_now < self.stall_front - 0.03):
                self.stall_front = front_now
                self.stall_since = self.sim_time
            stalled = self.stall_since is not None and self.sim_time - self.stall_since >= 1.5
            if (touching or stalled) and self.touch_since is None:
                self.touch_since = self.sim_time
                self.get_logger().info('Tunnel: reached it' + (' (stalled against it)' if stalled and not touching else '')
                                       + ', pushing gently')
            if self.touch_since is not None:
                a_forward = 0.3                      # ~6 N forward, keeps the frame against the arch
            else:
                speed = 0.08 if near else self.tunnel_speed
                a_forward = self.speed_kp * (speed - v_forward)
            self.publish(a_forward, a_left, heading, dt)
            if self.touch_since is not None and self.sim_time - self.touch_since >= self.tunnel_touch_time:
                return True
            if self.sim_time - self.state_start_time > self.tunnel_timeout:
                self.get_logger().warn('Tunnel: not reached, carrying on to clue 8 anyway')
                return True
            return False
        if visiting:
            corner_seen = False
            elapsed = self.sim_time - self.clue6_since
            if self.clue6_phase == 'line':
                # Slowly east along the line (once on it) until the board is big enough
                on_line = self.fresh(self.wall_time) and abs(self.wall[0] - wall_target) < 0.15
                speed = self.clue6_speed if on_line else self.clue6_step_speed
                a_forward = self.speed_kp * (speed - v_forward)
                seen = (self.front_board_time is not None and self.sim_time - self.front_board_time < 1.0
                        and self.front_board_area >= self.clue6_stop_area)
                if seen:
                    self.clue6_phase = 'hold'
                    self.clue6_since = self.sim_time
                    self.get_logger().info(f'Clue 6: in front of it ({self.front_board_area * 100:.1f}% '
                                           f'of the front image), holding {self.clue6_dwell:.0f} s')
                elif elapsed > self.clue6_timeout:
                    self.clue6_phase = 'done'
                    self.get_logger().warn('Clue 6: not found, back to the wall')
            else:
                a_forward = -self.position_kd * v_forward  # hold still
                if elapsed >= self.clue6_dwell:
                    self.clue6_phase = 'done'
                    self.get_logger().info('Clue 6: done, back to the wall')
        elif corner_seen and error < 0.4:
            # Close to the corner: hold the distance to the wall ahead as stiffly
            # as the wall beside (PD on the front range)
            a_forward = self.wall_kp * error - self.wall_kd * v_forward
        else:
            a_forward = self.speed_kp * (speed - v_forward)
        if lifted:
            a_forward = -self.position_kd * v_forward
            self.get_logger().warn(f'{name}: {self.altitude:.2f} m up (set {self.altitude_setpoint:.2f}) with the '
                                   f'wall out of sight - moving away from the wall until back down',
                                   throttle_duration_sec=1.0)
        self.publish(a_forward, a_left, heading, dt)
        wall = (f'{self.wall[0]:.2f} m {math.degrees(self.wall[1]):+.0f} deg'
                if self.fresh(self.wall_time) else 'lost')
        front = f'{self.front:.2f} m' if self.fresh(self.front_time) else 'none'
        self.get_logger().info(
            f'{name}: travelled {travelled:.2f} m, v fwd {v_forward:+.2f} (target {speed:.2f}'
            f'{", board in view" if board_near else ""}) left {v_left:+.2f}, '
            f'wall {wall}, front {front}, wind push {self.disturbance[0]:+.2f} '
            f'{self.disturbance[1]:+.2f} m/s^2, IMU gaps {self.imu_gaps}', throttle_duration_sec=1.0)

        if self.sim_time - self.state_start_time > length / self.cruise_speed + 30.0:
            self.get_logger().warn(f'{name}: no corner found after {travelled:.1f} m', once=True)
        # (Loose enough that gusts don't keep restarting it: the corner's position
        # reset uses the measured ranges, and the turn holds the next wall's distance)
        return self.settled(corner_seen and abs(error) < 0.12 and abs(v_forward) < 0.15, 0.3)

    def control_loop(self):
        if self.sim_time is None:
            return
        dt = 0.0 if self.last_control_time is None else self.sim_time - self.last_control_time
        self.last_control_time = self.sim_time
        if dt > 0.5:
            # The 20 Hz loop didn't run for a while (the process was held up -
            # heavy CPU or disk load): the drone got no commands meanwhile
            self.get_logger().warn(f'Control loop stalled for {dt:.1f} s (sim time) - no commands sent')

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'course'
        pose.pose.position.x, pose.pose.position.y = self.x, self.y
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        self.pose_pub.publish(pose)

        elapsed = 0.0 if self.state_start_time is None else self.sim_time - self.state_start_time
        if self.state == 'WAIT_CLOCK':
            self.set_state('REGISTER_DELAY')
        elif self.state == 'REGISTER_DELAY':
            if elapsed >= 1.0 and self.altitude is not None:
                self.send_score(0, 'NA')  # start the timer
                self.altitude_pid.reset()
                self.altitude_setpoint = self.ground_altitude = self.altitude
                self.hold_point = (self.x, self.y + 0.12)   # a little away from the south wall
                self.takeoff_turning = False
                self.set_state('TAKEOFF')
        elif self.state == 'TAKEOFF':
            # The south wall is right behind the spawn: hold a point a little
            # north of it (a gust at liftoff once carried the drone 0.6 m, to
            # within 0.16 m of the second drone), and turn to face along the
            # wall (east) on the way up - once started, the turn is kept (over
            # the second drone the downward range reads it as the ground). Once
            # the right sensor sees the wall, hold the distance to it instead.
            # (Clue 1 is the second drone's, so no hover here for the front camera)
            if not self.takeoff_turning:
                h = self.height_above_ground()
                self.takeoff_turning = h is not None and h >= self.takeoff_turn_altitude
            heading = LEGS[0][1] if self.takeoff_turning else START[2]
            airborne = (self.flying() and self.ground_altitude is not None and self.altitude is not None
                        and self.altitude >= self.ground_altitude + 0.04)
            if not airborne:
                # Still on the ground, where the IMU's velocity is held at zero:
                # any horizontal push here builds up speed the estimate never
                # sees (holding the point 0.12 m north sent the drone north at
                # ~0.7 m/s, unnoticed, 2 - 3 m from the wall). Lift straight up
                self.publish(0.0, 0.0, heading, dt)
                a_forward = None
            elif self.fresh(self.wall_time) and abs(wrap(LEGS[0][1] - self.yaw)) < 0.4:
                v_forward, v_left = self.body_velocity()
                ex, ey = self.hold_point[0] - self.x, self.hold_point[1] - self.y
                a_forward = (self.position_kp * (math.cos(self.yaw) * ex + math.sin(self.yaw) * ey)
                             - self.position_kd * v_forward)
                a_left = -self.wall_kp * (self.wall[0] - self.wall_distance) - self.wall_kd * v_left
            else:
                self.hold(self.hold_point, heading, dt)
                a_forward = None
            if a_forward is not None:
                self.publish(a_forward, a_left, heading, dt)
            at_height = abs(self.altitude - self.altitude_target) < 0.05
            if (at_height and abs(wrap(LEGS[0][1] - self.yaw)) < self.takeoff_ride_yaw) or elapsed > 12.0:
                # Straight into the ride: it finishes the turn and holds the wall distance
                self.enter_ride()
        elif self.state == 'TURN':
            if self.leg == 2 and self.tunnel_touch:
                self.altitude_target = self.tunnel_altitude
            # Turn on the spot to face along the next wall. Once the right
            # sensor sees that wall, hold the distance to it (the spawn is only
            # 0.25 m from the south wall, and a gust can push the drone onto it)
            heading = LEGS[self.leg][1]
            if self.fresh(self.wall_time) and abs(wrap(heading - self.yaw)) < 0.4:
                v_forward, v_left = self.body_velocity()
                a_left = -self.wall_kp * (self.wall[0] - self.wall_distance) - self.wall_kd * v_left
                self.publish(-self.position_kd * v_forward, a_left, heading, dt)
            else:
                self.hold(self.hold_point, heading, dt)
            if abs(wrap(heading - self.yaw)) < self.turn_ride_yaw or elapsed > 10.0:
                # (Riding finishes the turn: the ride holds the wall's direction)
                self.enter_ride()
        elif self.state == 'RIDE':
            if self.ride(dt):
                self.finish_leg()
        if self.high() or self.state == 'BACK_OFF':
            flow = 'none' if self.last_flow is None else f'{self.last_flow[0]:+.2f} {self.last_flow[1]:+.2f}'
            rng = f'{self.range_height:.2f}' if self.fresh(self.range_time) else '-'
            self.get_logger().info(
                f'{self.state}: est x {self.x:+.2f} y {self.y:+.2f} v {self.vx:+.2f} {self.vy:+.2f} '
                f'yaw {math.degrees(self.yaw):+.0f}, alt {self.altitude:.2f} vz {self.vertical_speed:+.2f}, '
                f'range {rng}, flow fwd/left {flow}, wind {self.disturbance[0]:+.2f} '
                f'{self.disturbance[1]:+.2f}', throttle_duration_sec=1.0)
        # (RIDE can switch to BACK_OFF earlier in this same tick, so the
        # high-state timeouts use the time since their own state began)
        elapsed = self.sim_time - self.state_start_time
        if self.state == 'BACK_OFF':
            # Back off and climb at once: the climb starts once clear of the
            # tunnel and wall (pressed against them, friction can stall it). At
            # the back-off point and high enough, straight on to the cross
            self.hold(self.hold_point, math.pi, dt)
            if (self.back_off_from is None or math.hypot(self.x - self.back_off_from[0], self.y - self.back_off_from[1])
                    > self.back_off_climb_distance):
                self.altitude_target = self.cruise_altitude
            near = math.hypot(self.hold_point[0] - self.x, self.hold_point[1] - self.y) < 0.15
            if near and self.altitude >= self.cross_climb_altitude:
                self.enter_cross()
            elif self.settled(near, 0.5) or elapsed > 6.0:
                self.enter_climb()
        elif self.state == 'CLIMB':
            # Straight up in open air, in front of the tunnel, until high enough
            # to start the cross (which climbs the rest of the way)
            self.hold(self.hold_point, math.pi, dt)
            if self.settled(self.altitude >= self.cross_climb_altitude, 0.3) or elapsed > 15.0:
                self.enter_cross()
        elif self.state == 'CROSS':
            # A point moving at cross_speed from the climb point to the plateau,
            # held east of the plateau's slope until (nearly) at cruise height
            sx, sy = self.cross_start
            tx, ty = self.plateau
            length = math.hypot(tx - sx, ty - sy)
            k_max = 1.0 + self.cross_overshoot / max(length, 1e-6)
            if self.altitude < self.cruise_altitude - 0.1 and sx > self.plateau_edge_x > tx:
                k_max = (sx - self.plateau_edge_x) / (sx - tx)
            step = self.cross_speed * dt / max(length, 1e-6)
            self.cross_k = max(self.cross_k, min(k_max, self.cross_k + step))
            k = self.cross_k
            self.hold((sx + k * (tx - sx), sy + k * (ty - sy)), math.pi, dt)
            if self.fresh(self.range_time):
                if self.range_height < self.plateau_range:
                    if self.plateau_under_since is None:
                        self.plateau_under_since = self.sim_time
                else:
                    self.plateau_under_since = None
            on_plateau = (self.plateau_under_since is not None
                          and self.sim_time - self.plateau_under_since >= self.plateau_confirm_time)
            if on_plateau and not self.plateau_seen:
                self.plateau_seen = True
                self.get_logger().info(f'Over the plateau (ground {self.range_height:.2f} m below)')
            readable = (self.clue8_in_cross and self.altitude >= self.cruise_altitude - 0.15
                        and self.front_board_time is not None and self.sim_time - self.front_board_time < 0.3
                        and self.front_board_area >= self.clue8_stop_area)
            if readable:
                self.clue8_yaw = wrap(self.yaw - self.front_board_bearing)
                self.get_logger().info(f'Clue 8: readable from the cross ({self.front_board_area * 100:.1f}% of the '
                                       f'front image) - holding {self.clue8_dwell:.1f} s here')
                self.set_state('CLUE8_HOLD')
            elif k >= 1.0 and (on_plateau or k >= k_max):
                if not on_plateau:
                    self.get_logger().warn('Plateau not confirmed by the range sensor - looking for clue 8 anyway')
                elif math.hypot(tx - self.x, ty - self.y) > 0.15:
                    self.get_logger().info(f'Cross: plateau reached {math.hypot(tx - self.x, ty - self.y):.2f} m '
                                           f'past the dead-reckoned plateau point')
                self.enter_clue8()
        elif self.state == 'CLUE8' and self.clue8_spin_phase is not None:
            # Looking around for clue 8 in steps, holding position
            seen = (self.front_board_time is not None and self.sim_time - self.front_board_time < 0.3
                    and self.front_board_area >= self.clue8_spin_min_area)
            target = wrap(math.pi - self.clue8_look[self.clue8_spin_phase])
            if seen and abs(self.yaw_rate) < 0.3:
                self.clue8_yaw = wrap(self.yaw - self.front_board_bearing)
                self.get_logger().info(f'Clue 8: seen looking around ({self.front_board_area * 100:.1f}% of the '
                                       f'front image) - heading {math.degrees(self.clue8_yaw):+.0f} deg toward it')
                self.end_clue8_spin()
            else:
                if self.clue8_look_since is None and abs(wrap(target - self.yaw)) < 0.05:
                    self.clue8_look_since = self.sim_time
                if (self.clue8_look_since is not None
                        and self.sim_time - self.clue8_look_since >= self.clue8_look_time):
                    self.clue8_spin_phase += 1
                    self.clue8_look_since = None
                    if self.clue8_spin_phase >= len(self.clue8_look):
                        self.get_logger().warn('Clue 8: not seen looking around - searching west')
                        self.clue8_yaw = math.pi
                        self.end_clue8_spin()
                if self.clue8_spin_phase is not None:
                    target = wrap(math.pi - self.clue8_look[self.clue8_spin_phase])
                self.hold(self.clue8_point, target, dt)
            if self.clue8_spin_phase is not None and elapsed > 20.0:
                self.get_logger().warn('Clue 8: looking around timed out - searching west')
                self.clue8_yaw = math.pi
                self.end_clue8_spin()
        elif self.state == 'CLUE8':
            # Toward clue 8, centring it in the front camera by turning to face
            # it: hold a point that moves that way (a plain speed loop at these
            # low speeds has too little push against the gusts, and stalls for
            # seconds at the plateau's edge). Quicker while the board is still
            # small. (Facing west and sliding sideways instead lost the board
            # off the image's edge when the drone was well off its estimate)
            seen = self.front_board_time is not None and self.sim_time - self.front_board_time < 1.0
            near = seen and self.front_board_area >= self.clue8_near_area
            v_forward = self.clue8_speed if near else self.clue8_far_speed
            v_left = 0.0
            if seen and self.sim_time - self.front_board_time < 0.3:
                self.clue8_yaw = wrap(self.yaw - self.front_board_bearing)
            elapsed = self.sim_time - self.clue8_search_start
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            px = self.clue8_point[0] + (c * v_forward - s * v_left) * dt
            py = self.clue8_point[1] + (s * v_forward + c * v_left) * dt
            lead = math.hypot(px - self.x, py - self.y)
            if lead > self.clue8_lead:   # never far ahead of the drone (no wind-up)
                px = self.x + (px - self.x) * self.clue8_lead / lead
                py = self.y + (py - self.y) * self.clue8_lead / lead
            self.clue8_point = (px, py)
            self.hold(self.clue8_point, self.clue8_yaw, dt)
            # The plateau's west edge (clue 8 stands near it): over the plateau for
            # 3 s, then the ground drops away for 0.5 s. (At an edge the range
            # sensor flickers between the two heights, so neither is instant.)
            if self.fresh(self.range_time):
                if self.range_height < self.plateau_range:
                    if self.plateau_since is None:
                        self.plateau_since = self.sim_time
                    self.off_edge_since = None
                elif self.range_height > self.plateau_range + 0.4:
                    if self.plateau_since is not None and self.sim_time - self.plateau_since > 3.0:
                        if self.off_edge_since is None:
                            self.off_edge_since = self.sim_time
                    else:
                        self.plateau_since = None
            off_edge = self.off_edge_since is not None and self.sim_time - self.off_edge_since > 0.5
            if seen and self.front_board_area >= self.clue8_stop_area:
                self.get_logger().info(f'Clue 8: in front of it ({self.front_board_area * 100:.1f}% of '
                                       f'the front image), holding {self.clue8_dwell:.0f} s')
                self.set_state('CLUE8_HOLD')
            elif off_edge:
                self.get_logger().warn('Clue 8: reached the plateau edge without it - stopping')
                self.set_state('CLUE8_HOLD')
            elif elapsed > self.clue8_timeout:
                self.get_logger().warn('Clue 8: not found')
                self.set_state('CLUE8_HOLD')
        elif self.state == 'CLUE8_HOLD':
            v_forward, v_left = self.body_velocity()
            # Keep facing the board (the approach may have turned the drone off west)
            self.publish(-self.position_kd * v_forward, -self.position_kd * v_left, self.clue8_yaw, dt)
            if elapsed >= self.clue8_dwell:
                self.hold_point = (self.x, self.y)
                # clue_finder reads and submits the boards still in view, then
                # says so on /drone/clues_flushed and the timer is stopped
                self.stop_pending_since = self.sim_time
                self.set_state('DONE')
        elif self.state == 'RECOVER':
            self.hold(self.recover_point, self.recover_yaw, dt)
            reached = math.hypot(self.recover_point[0] - self.x, self.recover_point[1] - self.y) < 0.1
            if self.settled(reached, 0.5) or elapsed > self.recover_time:
                self.resume()
        elif self.state == 'DONE':
            # Don't wait for clue_finder for ever (it may not be running)
            if (self.stop_pending_since is not None
                    and self.sim_time - self.stop_pending_since > self.clue_wait):
                self.get_logger().warn('No word from clue_finder, stopping the timer anyway')
                self.stop_timer()
            self.hold(self.hold_point, self.clue8_yaw, dt)   # hover where clue 8 was read, facing it
        self.watchdog()

    # ---------------------------------------------------------------- transitions

    def finish_leg(self):
        """End of a wall: corner (reset the position from the two walls) or tunnel."""
        self.hold_point = (self.x, self.y)
        self.get_logger().info(f'Corner at the end of the {LEGS[self.leg][0]} '
                               f'(travelled {math.hypot(self.x - self.leg_start[0], self.y - self.leg_start[1]):.2f} m)')
        # (front < 1 m: really in the corner, not a watchdog skip mid-wall)
        walls_seen = (self.fresh(self.wall_time) and self.fresh(self.front_time)
                      and self.front < 1.0 and self.wall[0] < self.max_wall_range)
        if self.leg in (0, 1) and walls_seen:
            # In a corner both walls are measured: a known point. (Dead reckoning
            # is typically 1.5 - 3 m off by here; this is within ~2 cm.)
            if self.leg == 0:   # facing east: east wall ahead, south wall on the right
                x, y = EAST_WALL_X - self.front, SOUTH_WALL_Y + self.wall[0]
            else:               # facing north: north wall ahead, east wall on the right
                x, y = EAST_WALL_X - self.wall[0], NORTH_WALL_Y - self.front
            self.get_logger().info(f'Corner: position reset from the walls to x {x:+.2f} y {y:+.2f} '
                                   f'(dead reckoning was {self.x - x:+.2f} {self.y - y:+.2f} off)')
            self.x, self.y = x, y
            self.hold_point = (x, y)
        if self.leg == 2 and not self.tunnel_touch:
            # At clue 7 (the tunnel bonus): climb now, moving 0.5 m south off the
            # north wall at the same time - the old back-off point's line, so the
            # cross to the plateau starts where it always did. (x and y are from
            # the north-east corner's reset, 1 - 1.5 m back)
            self.get_logger().info(f'Clue 7 done (tunnel bonus by reading it) - climbing to clue 8 from '
                                   f'x {self.x:+.2f} y {self.y:+.2f}')
            self.hold_point = (self.x, self.y - 0.5)
            self.back_off_from = None       # climb at once: nothing to push off from
            self.set_state('BACK_OFF')
        elif self.leg == 2:
            # Touched the tunnel's east face: a known point, so reset x and y
            wall = self.wall[0] if self.fresh(self.wall_time) else self.tunnel_wall_distance
            self.x, self.y = self.tunnel_touch_x, NORTH_WALL_Y - wall
            self.vx = self.vy = 0.0
            self.get_logger().info(f'Touched the tunnel (bonus +5) - position reset to '
                                   f'x {self.x:+.2f} y {self.y:+.2f}')
            # Back off into open air before climbing: 0.5 m east (off the
            # tunnel) and 0.5 m south (off the north wall) - pressed against a
            # wall, its friction can stall the climb
            self.hold_point = (self.x + 0.5, self.y - 0.5)
            self.back_off_from = (self.x, self.y)
            self.set_state('BACK_OFF')
        elif self.leg + 1 < self.legs:
            self.leg += 1
            self.set_state('TURN')
        else:
            # clue_finder reads and submits the boards still in view, then
            # says so on /drone/clues_flushed and the timer is stopped
            self.stop_pending_since = self.sim_time
            self.set_state('DONE')

    def enter_climb(self):
        self.hold_point = (self.x, self.y)
        self.altitude_target = self.cruise_altitude
        self.set_state('CLIMB')

    def enter_cross(self):
        self.cross_start = (self.x, self.y)
        self.cross_k = 0.0
        self.plateau_seen = False
        self.plateau_under_since = None
        self.set_state('CROSS')

    def enter_clue8(self):
        self.plateau_since = self.off_edge_since = None
        self.clue8_point = (self.x, self.y)
        self.clue8_yaw = math.pi
        self.clue8_search_start = self.sim_time
        seen = (self.front_board_time is not None and self.sim_time - self.front_board_time < 0.5
                and self.front_board_area >= self.clue8_spin_min_area)
        self.clue8_spin_phase = 0 if self.clue8_spin and self.clue8_look and not seen else None
        self.clue8_look_since = None
        self.set_state('CLUE8')
        if self.clue8_spin_phase is not None:
            self.get_logger().info('Clue 8: not in view - looking around for it (clockwise first)')

    def end_clue8_spin(self):
        self.clue8_spin_phase = None
        self.clue8_point = (self.x, self.y)
        self.clue8_search_start = self.sim_time

    def enter_ride(self):
        self.leg_start = (self.x, self.y)
        self.set_state('RIDE')
        self.get_logger().info(f'Riding the {LEGS[self.leg][0]}')

    # ---------------------------------------------------------------- stuck watchdog

    def watchdog(self):
        """Recover when a state that should make progress hasn't for watchdog_time."""
        if self.state not in self.watched_states or self.altitude is None:
            self.progress_anchor = None
            return
        front = self.front if self.fresh(self.front_time) else None
        wall = self.wall[0] if self.fresh(self.wall_time) else None
        now = (self.x, self.y, self.altitude, self.yaw, self.sim_time, front, wall)
        a = self.progress_anchor
        # Pinned against something the position estimate drifts and would look
        # like progress, so: climbing states only count height, and the wall ride
        # counts the measured ranges (to the wall ahead and beside) and yaw
        moved = False
        if a is not None and self.state == 'RIDE':
            moved = (abs(wrap(now[3] - a[3])) > 0.15
                     or (front is not None and a[5] is not None and abs(front - a[5]) > 0.15)
                     or (wall is not None and a[6] is not None and abs(wall - a[6]) > 0.15)
                     or (front is None and math.hypot(now[0] - a[0], now[1] - a[1]) > 0.15))
        elif a is not None and self.state not in ('TAKEOFF', 'CLIMB'):
            moved = (math.hypot(now[0] - a[0], now[1] - a[1]) > 0.15
                     or abs(wrap(now[3] - a[3])) > 0.15)
        if a is None or moved or abs(now[2] - a[2]) > 0.08:
            self.progress_anchor = now
            return
        if self.sim_time - a[4] < self.watchdog_time:
            return
        stuck = self.state
        limit = self.max_ride_recoveries if stuck == 'RIDE' else self.max_recoveries
        if self.recoveries >= limit:
            self.get_logger().warn(f'Watchdog: still stuck in {stuck} after {self.recoveries} recoveries '
                                   f'- skipping to the next step')
            self.skip(stuck)
            return
        # Back away from what it's pushing against: the opposite of the
        # controller's average push, or away from a wall the range sensors see
        push_f, push_l = self.control_accel_avg
        wall_beside = self.fresh(self.wall_time) and self.wall[0] < 0.35
        wall_ahead = self.fresh(self.front_time) and self.front < 0.45
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        norm = math.hypot(push_f, push_l)
        if norm > 0.2:
            esc_f, esc_l = -push_f / norm, -push_l / norm
        else:
            # No clear push (e.g. pinned by the wind at liftoff): head for the
            # middle of the arena - every wall is on its edge
            to_x, to_y = -self.x, -self.y
            n = math.hypot(to_x, to_y) or 1.0
            esc_f, esc_l = (c * to_x + s * to_y) / n, (-s * to_x + c * to_y) / n
        # Never escape into a wall that is right there
        if wall_beside:
            esc_l = min(esc_l, -0.5) if self.wall_on_left else max(esc_l, 0.5)
        if wall_ahead:
            esc_f = min(esc_f, -0.5)
        norm = math.hypot(esc_f, esc_l)
        esc_f, esc_l = esc_f / norm, esc_l / norm
        ex, ey = c * esc_f - s * esc_l, s * esc_f + c * esc_l
        self.recover_point = (self.x + self.recover_distance * ex, self.y + self.recover_distance * ey)
        self.recover_yaw = self.yaw
        self.recover_from = stuck
        self.recover_state_start = self.state_start_time
        # Against an obstacle the wind cancel winds up (it reads the wall's push
        # as wind and pushes harder into it): start the recovery from zero
        self.disturbance = (0.0, 0.0)
        self.recoveries += 1
        self.get_logger().warn(f'Watchdog: no progress in {stuck} for {self.watchdog_time:.0f} s '
                               f'(push fwd {push_f:+.2f} left {push_l:+.2f} m/s^2) - backing off '
                               f'{self.recover_distance:.1f} m (recovery {self.recoveries})')
        self.set_state('RECOVER')

    def resume(self):
        """Back to the state that got stuck, from the new position."""
        state = self.recover_from
        self.recover_from = None
        self.get_logger().info(f'Watchdog: recovered, resuming {state}')
        if state == 'CROSS':
            self.cross_start = (self.x, self.y)
            self.cross_k = 0.0
        elif state == 'CLUE8':
            self.clue8_point = (self.x, self.y)
        elif state in ('TURN', 'CLIMB'):
            self.hold_point = (self.x, self.y)
        self.set_state(state, resume=True)
        # Keep the state's own clock: its timeouts (tunnel 40 s, clue 8 30 s,
        # turn/climb fallbacks) still fire, so stuck -> recover -> resume can't loop
        self.state_start_time = self.recover_state_start

    def skip(self, state):
        """Give up on a stuck state: carry on as if it had finished."""
        if state == 'TAKEOFF':
            self.hold_point = (self.x, self.y)
            self.set_state('TURN')
        elif state == 'TURN':
            self.enter_ride()
        elif state == 'BACK_OFF':
            self.enter_climb()
        elif state == 'CLIMB':
            self.enter_cross()
        elif state == 'CROSS':
            self.enter_clue8()
        elif state == 'CLUE8':
            self.set_state('CLUE8_HOLD')
        elif state == 'RIDE':
            self.finish_leg()   # this wall is done (a stuck tunnel leg goes on to the climb)


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = DroneWallRide()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
