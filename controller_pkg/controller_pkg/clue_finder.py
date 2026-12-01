#!/usr/bin/env python3
"""Clue finder: find, read and submit clue boards seen by the drone's cameras.

Runs as its own process next to a flight controller (drone_wall_ride), so the
camera work can never slow the flight control down, and its window runs on
the main thread (OpenCV's Qt windows hang when used from any other thread).

  - looks for complete clue boards in the left / front / right cameras with
    sign_detector (the team notebook's clue finder, improved), on a half-size
    copy of the 1280 x 960 side images
  - while a board is in view, keeps its 5 biggest views; once it has been out
    of view for sign_lost_time, reads them with clue_reader and votes (bigger
    views count more; only readings whose clue type is within one letter of a
    keyword count). Views whose letters are under min_letter_px (a board far
    away) aren't read at all - they'd only add a wrong guess - so a board seen
    only from far away is logged but not submitted
  - logs the reading, saves the best frame and the flattened banner to
    <photo_dir>/clues_<time>/ with a clues_read.csv table, and (submit_clues)
    sends it to /score_tracker - location = the clue type's number (SIZE 1 ...
    BANDIT 8) - again only if a later view changes the answer
  - a board seen again (within 1 m of an earlier capture, or with the same
    clue type) counts as the same board

The flight controller's state (/drone/state) says when to look: only while it
is flying its route (active_states), or always if no state is ever received (e.g.
with the keyboard teleop). When the state becomes DONE, boards still in view
are read and submitted, then /drone/clues_flushed is published so the
controller can stop the timer after the last clue.

Every complete board it sees is also published on /drone/board_bearing (its
direction from the camera), which the flight controller uses to correct its
position on boards at known places.

In landmark_states it also looks for the BACK of a board (a plain blue
rectangle) in the front camera, or failing that the windsock above clue 8 (a
chain of bright red balls), and publishes where it is in the image on
/drone/landmark (frame_id 'back' or 'windsock'; x, y = image position as
(pixel - centre) / focal length, right and down positive; z = image fraction).
The second drone finds clue 8 from behind with it.

Once the controller has been in any of final_states, only final_locations are
submitted (the second drone, on its way to clue 8, sees other boards from far
away; a misread one must not overwrite its clues 1 - 4). Optionally
(min_submit_area) a board seen only small isn't submitted, and
(other_submitted_topic) neither is a clue the other drone already submitted.

Topics: /left_camera/image_raw, /camera/image_raw, /right_camera/image_raw,
        /drone/state, /drone/status, /drone/pose_estimate (sub),
        /score_tracker, /drone/clues_flushed, /drone/board_bearing,
        /drone/board_identified, /drone/clue_submitted (pub).
"""
import math
import os
import signal
import time
from datetime import datetime

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from std_msgs.msg import Empty, String

from controller_pkg import clue_reader, sign_detector

WINDOW = 'Drone Cameras'
# Relative names: a drone run in a namespace (drone2) gets its own cameras
CAMERAS = [('left', 'left_camera/image_raw'), ('front', 'camera/image_raw'),
           ('right', 'right_camera/image_raw')]
# Horizontal field of view of each camera [rad] (drone_gazebo.xacro)
CAMERA_FOV = {'left': math.radians(70.0), 'front': math.radians(60.0), 'right': math.radians(70.0)}


def detect_scaled(image, width):
    """sign_detector.detect on a downscaled copy, corners mapped back to full size."""
    scale = image.shape[1] / float(width)
    if scale <= 1.05:
        return sign_detector.detect(image)
    small = cv2.resize(image, (width, int(round(image.shape[0] / scale))), interpolation=cv2.INTER_AREA)
    detection = sign_detector.detect(small)
    if detection is None:
        return None
    corners = (detection.corners * scale).astype(np.float32)
    return sign_detector.SignDetection(corners, detection.area * scale * scale, detection.area_fraction,
                                       detection.banner_fraction, tuple(corners.mean(axis=0)))


def letter_height(detection):
    """Approximate height of the banner letters in the image [px]: they are
    about a tenth of the board's height (16 mm on a 0.16 m board)."""
    c = detection.corners
    board = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2.0
    return 0.1 * board


class ClueFinder(Node):

    def __init__(self):
        super().__init__('clue_finder')
        self.declare_parameter('team_id', 'TeamFizz')
        self.declare_parameter('team_password', 'pass1234')
        self.declare_parameter('show_cameras', True)        # left | front | right window
        self.declare_parameter('rate', 5.0)                 # Hz, camera processing
        self.declare_parameter('detect_width', 720)         # px, images are shrunk to this to find boards
        self.declare_parameter('sign_lost_time', 1.0)       # s out of view before a board is read
        self.declare_parameter('views_to_read', 5)          # biggest views of each board that are read
        self.declare_parameter('min_letter_px', 6.0)        # views with smaller letters are not read (garbage)
        self.declare_parameter('read_clues', True)
        self.declare_parameter('clue_model', '')            # '' = trained CNN (.onnx); a .yml = older SVM
        self.declare_parameter('submit_clues', True)        # send readings to /score_tracker
        # Clue locations this drone submits. A second drone covers clues 1 - 4, and
        # the score tracker keeps the latest answer per location, so a misread
        # here must never overwrite its answers
        self.declare_parameter('submit_locations', [5, 6, 7, 8])
        # Controller states to look for boards in (not on the ground, not once done)
        # (TAKEOFF too: clue 1 faces the spawn, the front camera sees it while climbing)
        self.declare_parameter('active_states', ['TAKEOFF', 'RIDE', 'TURN', 'BACK_OFF', 'CLIMB',
                                                 'CROSS', 'CLUE8', 'CLUE8_HOLD', 'RECOVER'])
        # Cameras used. The right one faces the arena wall the whole ride (it has
        # never read a board), so it is off: unsubscribed, the bridge (lazy) stops
        # asking Gazebo for it and Gazebo stops rendering it - 40% of the pixels
        self.declare_parameter('cameras', ['front', 'left'])
        # States the side cameras are subscribed in: the low wall ride. Up high
        # (climb, plateau, clue 8) only the front camera is useful
        # (RECOVER too: a recovery during the wall ride shouldn't cut a board short)
        self.declare_parameter('side_camera_states', ['TAKEOFF', 'TURN', 'RIDE', 'RECOVER'])
        self.declare_parameter('record_interval', 0.0)      # s between saved raw frames, 0 = off
        self.declare_parameter('landmark_states', [''])     # states to look for a board's back / the windsock in
        self.declare_parameter('final_states', [''])        # after any of these, only final_locations are submitted
        self.declare_parameter('final_locations', [8])
        # A board whose biggest view covers less than this isn't submitted (far,
        # single-view reads are mostly wrong); 0 = off
        self.declare_parameter('min_submit_area', 0.0)
        # The same for clue 8 alone (the first drone reads clue 7 legitimately
        # from ~0.7% side views, but clue 8 must be read up close)
        self.declare_parameter('clue8_min_submit_area', 0.0)
        # A reading held back for a small view is still submitted when the drone
        # is done (flush), if nothing better was sent for that clue by then
        self.declare_parameter('submit_held_back_at_end', False)
        # The other drone's drone/clue_submitted topic: clue locations it has
        # submitted aren't submitted by this one (so a worse read can't replace a good one)
        self.declare_parameter('other_submitted_topic', '')
        self.declare_parameter('photo_dir', '~/drone_images')

        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.team_id = p('team_id')
        self.team_password = p('team_password')
        self.show_cameras = bool(p('show_cameras'))
        self.period = 1.0 / float(p('rate'))
        self.detect_width = int(p('detect_width'))
        self.sign_lost_time = float(p('sign_lost_time'))
        self.views_to_read = int(p('views_to_read'))
        self.min_letter_px = float(p('min_letter_px'))
        self.submit_clues = bool(p('submit_clues'))
        self.submit_locations = [int(n) for n in p('submit_locations')]
        self.active_states = list(p('active_states'))
        self.cameras = [(name, topic) for name, topic in CAMERAS if name in list(p('cameras'))]
        self.side_camera_states = list(p('side_camera_states'))
        self.record_interval = float(p('record_interval'))
        self.landmark_states = [s for s in p('landmark_states') if s]
        self.final_states = [s for s in p('final_states') if s]
        self.final_locations = [int(n) for n in p('final_locations')]
        self.min_submit_area = float(p('min_submit_area'))
        self.clue8_min_submit_area = float(p('clue8_min_submit_area'))
        self.submit_held_back_at_end = bool(p('submit_held_back_at_end'))
        self.held_back = {}     # location -> value read only from small views
        self.other_read = set()
        if p('other_submitted_topic'):
            self.create_subscription(String, p('other_submitted_topic'), self.other_submitted_callback, 10)
        self.final = False
        self.latest_landmark = None
        self.folder = os.path.join(os.path.expanduser(p('photo_dir')),
                                   datetime.now().strftime('clues_%Y%m%d_%H%M%S'))
        self.reader = None
        if bool(p('read_clues')):
            try:
                self.reader = clue_reader.ClueReader(p('clue_model') or None)
                self.get_logger().info(f'Clue reader: {self.reader.kind} model {self.reader.model_path}')
            except Exception as error:  # noqa: BLE001
                self.get_logger().error(f'Clue reader disabled - {error}')

        self.bridge = CvBridge()
        self.score_pub = self.create_publisher(String, '/score_tracker', 10)
        self.flushed_pub = self.create_publisher(Empty, 'drone/clues_flushed', 1)
        # Direction of every complete board seen (the flight controller uses
        # boards at known places to correct its position)
        self.bearing_pub = self.create_publisher(PointStamped, 'drone/board_bearing', 10)
        # Each board read: "camera,location,TYPE,VALUE" (the flight controller
        # uses known boards as landmarks)
        self.identified_pub = self.create_publisher(String, 'drone/board_identified', 10)
        self.submitted_pub = self.create_publisher(String, 'drone/clue_submitted', 10)   # "location,value"
        self.landmark_pub = self.create_publisher(PointStamped, 'drone/landmark', 10)
        self.frames = {}            # camera -> latest message
        self.processed = {}         # camera -> stamp of the last frame processed
        self.images = {}            # camera -> last converted frame (for the window)
        self.subscriptions_by_camera = {}
        self.frame_counts = {}
        self.create_timer(5.0, self.log_cameras)
        self.create_subscription(String, 'drone/state', self.state_callback, 10)
        self.create_subscription(String, 'drone/status', self.status_callback, 1)
        self.create_subscription(PoseStamped, 'drone/pose_estimate', self.pose_callback, 1)

        self.state = None           # controller state, None = never heard (look all the time)
        self.status = ''
        self.pose = (0.0, 0.0)
        self.flushed = False
        self.events = {}            # camera -> board in view: views, best view, pose, last seen
        self.boards = []            # saved boards
        self.submitted = {}         # location -> value sent
        self.latest_detections = {}
        self.last_record = None
        self.update_subscriptions()
        self.get_logger().info(f'Clue finder started, saving to {self.folder} '
                               f'(cameras: {", ".join(n for n, _ in self.cameras)})')

    # ---------------------------------------------------------------- inputs

    def make_camera_callback(self, name):
        def callback(msg):
            self.frames[name] = msg
            self.frame_counts[name] = self.frame_counts.get(name, 0) + 1
        return callback

    def log_cameras(self):
        """Every 5 s: frames received per camera (a camera that stops is obvious)."""
        rates = ', '.join(f'{name} {self.frame_counts.get(name, 0) / 5.0:.1f} Hz'
                          for name in self.subscriptions_by_camera) or 'none subscribed'
        self.get_logger().info(f'Cameras ({self.state}): {rates}')
        self.frame_counts = {}

    def state_callback(self, msg):
        if msg.data != self.state:
            self.state = msg.data
            self.update_subscriptions()     # (reads and submits a board a side camera was seeing)
            if self.state in self.final_states and not self.final:
                # Read and submit the boards still in view first (the last one
                # before the final stretch is often still in the front camera)
                for camera in list(self.events):
                    self.save_board(camera, self.events.pop(camera))
                self.final = True
                self.get_logger().info(f'From now on only submitting clue(s) {self.final_locations}')

    def wanted(self, name):
        """Whether a camera should be subscribed in the current state."""
        if self.state is None:
            return True             # controller not heard yet: look with everything
        if self.state not in self.active_states:
            return False
        return name == 'front' or self.state in self.side_camera_states

    def update_subscriptions(self):
        """Subscribe only to the cameras that can see boards now. The bridge is
        lazy, so an unsubscribed camera is neither copied nor rendered."""
        for name, topic in self.cameras:
            subscribed = name in self.subscriptions_by_camera
            if self.wanted(name) and not subscribed:
                self.subscriptions_by_camera[name] = self.create_subscription(
                    Image, topic, self.make_camera_callback(name), 1)
            elif not self.wanted(name) and subscribed:
                self.destroy_subscription(self.subscriptions_by_camera.pop(name))
                self.frames.pop(name, None)
                self.images.pop(name, None)
                self.latest_detections.pop(name, None)
                if name in self.events:
                    # A board was in view: read it now
                    self.save_board(name, self.events.pop(name))

    def status_callback(self, msg):
        self.status = msg.data

    def pose_callback(self, msg):
        self.pose = (msg.pose.position.x, msg.pose.position.y)

    def looking(self):
        return self.state is None or self.state in self.active_states

    # ---------------------------------------------------------------- work

    def step(self):
        """Process the latest frame of each camera. Returns the window image (or None)."""
        if self.state == 'DONE' and not self.flushed:
            # The flight is over (the cameras are unsubscribed by now): read and
            # submit boards still in view, then tell the controller it can stop the timer
            self.flush()
        if not self.frames:
            return None
        stamps = {name: m.header.stamp.sec + m.header.stamp.nanosec / 1e9
                  for name, m in self.frames.items()}
        now = max(stamps.values())
        # Only frames that arrived since the last step are converted and searched
        images = {}
        for name, msg in list(self.frames.items()):
            if self.processed.get(name) != stamps[name]:
                self.processed[name] = stamps[name]
                images[name] = self.images[name] = self.bridge.imgmsg_to_cv2(
                    msg, desired_encoding='bgr8')
        if self.looking():
            self.find_boards(images, now)
        if self.state in self.landmark_states and 'front' in images:
            self.find_landmark(images['front'])
        elif self.state not in self.landmark_states:
            self.latest_landmark = None
        if (self.record_interval > 0.0
                and (self.last_record is None or now - self.last_record >= self.record_interval)):
            self.last_record = now
            os.makedirs(os.path.join(self.folder, 'frames'), exist_ok=True)
            for name, image in images.items():
                cv2.imwrite(os.path.join(self.folder, 'frames', f'{now:08.1f}_{name}.png'), image)
        return self.build_window(self.images) if self.show_cameras else None

    def find_landmark(self, image):
        """The back of a board (a complete, all-blue clue board outline), else the
        windsock (the biggest patch of saturated red: its balls), in the front
        camera. Published on drone/landmark."""
        height, width = image.shape[:2]
        focal = (width / 2.0) / math.tan(CAMERA_FOV['front'] / 2.0)
        found = None
        back = sign_detector.detect(image, min_banner_fraction=0.0, max_banner_fraction=0.15)
        if back is not None:
            found = ('back', back.centre, back.area_fraction, back.corners)
        else:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            red = cv2.inRange(hsv, np.array([0, 200, 50]), np.array([8, 255, 255]))
            red |= cv2.inRange(hsv, np.array([172, 200, 50]), np.array([180, 255, 255]))
            count, _, stats, _ = cv2.connectedComponentsWithStats(red)
            if count > 1:
                i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                x, y, w, h, area = stats[i]
                if area >= 60:
                    # Its top: the ball hanging right under the anchor swings least
                    found = ('windsock', (x + w / 2.0, float(y)), area / float(width * height),
                             np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32))
        self.latest_landmark = found
        if found is None:
            return
        kind, (u, v), fraction, _ = found
        msg = PointStamped()
        msg.header.stamp = self.frames['front'].header.stamp
        msg.header.frame_id = kind
        msg.point.x = (u - width / 2.0) / focal
        msg.point.y = (v - height / 2.0) / focal
        msg.point.z = float(fraction)
        self.landmark_pub.publish(msg)

    def flush(self):
        for camera in list(self.events):
            self.save_board(camera, self.events.pop(camera))
        if self.submit_held_back_at_end:
            for location, value in self.held_back.items():
                if location in self.submitted or location in self.other_read:
                    continue
                self.submitted[location] = value
                msg = String(data=f'{self.team_id},{self.team_password},{location},{value}')
                self.score_pub.publish(msg)
                self.submitted_pub.publish(String(data=f'{location},{value}'))
                self.get_logger().info(f'Clue {location}: no closer view - sending the far reading: {msg.data}')
        self.flushed = True
        self.get_logger().info(f'Clue boards captured: {len(self.boards)}')
        self.flushed_pub.publish(Empty())

    def publish_bearing(self, name, image, detection):
        """Board direction in the camera: x = bearing [rad] (positive = toward the
        image's right), y = fraction of the image the board covers, z = how far
        below the image centre it is ((pixel - centre) / focal length). Stamped
        with the image time, frame_id = camera name."""
        width = image.shape[1]
        focal = (width / 2.0) / math.tan(CAMERA_FOV[name] / 2.0)
        msg = PointStamped()
        msg.header.stamp = self.frames[name].header.stamp
        msg.header.frame_id = name
        msg.point.x = math.atan((detection.centre[0] - width / 2.0) / focal)
        msg.point.y = float(detection.area_fraction)
        msg.point.z = (detection.centre[1] - image.shape[0] / 2.0) / focal
        self.bearing_pub.publish(msg)

    def find_boards(self, images, now):
        for name, image in images.items():
            detection = detect_scaled(image, self.detect_width)
            self.latest_detections[name] = detection
            event = self.events.get(name)
            if detection is not None:
                self.publish_bearing(name, image, detection)
                if event is None:
                    event = self.events[name] = {'score': -1.0, 'views': []}
                    self.get_logger().info(f'Clue board in view of the {name} camera '
                                           f'(estimate x {self.pose[0]:+.2f} y {self.pose[1]:+.2f})')
                event['last_seen'] = now
                views = event['views']
                views.append((detection.score, image, detection))
                views.sort(key=lambda v: v[0], reverse=True)
                del views[self.views_to_read:]
                if detection.score > event['score']:
                    event.update(score=detection.score, image=image, detection=detection, pose=self.pose)
            elif event is not None and now - event['last_seen'] >= self.sign_lost_time:
                self.save_board(name, self.events.pop(name))

    def save_board(self, camera, event, same_board_distance=1.0):
        """Read a board's views (vote), save its best view, submit the clue."""
        x, y = event['pose']
        image, detection = event['image'], event['detection']
        votes, frames = {}, 0
        largest_letters = max(letter_height(d) for _, _, d in event['views'])
        if self.reader is not None:
            for _, view, view_detection in event['views']:
                if letter_height(view_detection) < self.min_letter_px:
                    continue  # too far away to read - it would only add a wrong guess
                reading = self.reader.read(sign_detector.flatten(view, view_detection))
                # Only plausible readings vote: the clue type must be within one
                # letter of a real keyword (a blurry view reads as garbage)
                if reading['value'] and reading['type_distance'] <= 1:
                    key = (reading['type'], reading['value'])
                    # Weighted by size and by the CNN's confidence (its least sure
                    # character), so a small, unsure view can't outvote clear ones
                    weight = view_detection.area * max(0.05, reading['confidence'])
                    votes[key] = votes.get(key, 0.0) + weight
                    frames += 1
        reading = max(votes, key=votes.get) if votes else None
        previous = next((b for b in self.boards
                         if math.hypot(b['pose'][0] - x, b['pose'][1] - y) < same_board_distance
                         or (reading is not None and b['reading'] is not None
                             and b['reading'][0] == reading[0])), None)
        if previous is not None:
            for key, weight in previous['votes'].items():
                votes[key] = votes.get(key, 0.0) + weight
            frames += previous['frames']
            reading = max(votes, key=votes.get) if votes else None
            self.boards.remove(previous)
        better_view = previous is None or event['score'] > previous['score']
        number = len(self.boards) + 1 if previous is None else previous['number']

        os.makedirs(self.folder, exist_ok=True)
        if better_view:
            if previous is not None:
                for suffix in ('.png', '_banner.png'):
                    try:
                        os.remove(os.path.join(self.folder, previous['stem'] + suffix))
                    except OSError:
                        pass
            stem = f'board_{number:02d}_{camera}_x{x:+.2f}_y{y:+.2f}'
            cv2.imwrite(os.path.join(self.folder, stem + '.png'), image)
            cv2.imwrite(os.path.join(self.folder, stem + '_banner.png'),
                        sign_detector.flatten(image, detection))
        else:
            stem = previous['stem']
        self.boards.append({'number': number, 'pose': (x, y) if better_view else previous['pose'],
                            'score': event['score'] if better_view else previous['score'],
                            'stem': stem, 'votes': votes, 'frames': frames, 'reading': reading})

        if reading is None:
            text = (f'not read (letters ~{largest_letters:.0f} px, need {self.min_letter_px:.0f})'
                    if largest_letters < self.min_letter_px else 'not read')
        else:
            agree = votes[reading] / max(1e-9, sum(votes.values()))
            text = f'reads {reading[0]} = {reading[1]} ({agree:.0%} of the vote over {frames} views)'
        what = 'captured' if previous is None else 'seen again'
        self.get_logger().info(
            f'Clue board {number} {what} by the {camera} camera '
            f'({detection.area_fraction * 100:.1f}% of the image): {text} '
            f'-> {os.path.join(self.folder, stem)}.png')
        self.write_table()
        if reading is not None:
            msg = String()
            msg.data = f'{camera},{clue_reader.KEYWORDS.index(reading[0]) + 1},{reading[0]},{reading[1]}'
            self.identified_pub.publish(msg)
        if self.submit_clues and reading is not None:
            location = clue_reader.KEYWORDS.index(reading[0]) + 1
            if location not in self.submit_locations:
                self.get_logger().info(f'Clue {location} is not this drone\'s - not submitted')
            elif self.final and location not in self.final_locations:
                self.get_logger().info(f'Clue {location}: only clue(s) {self.final_locations} now - not submitted')
            elif location in self.other_read:
                self.get_logger().info(f'Clue {location}: already submitted by the other drone - not submitted')
            elif max(d.area_fraction for _, _, d in event['views']) < max(
                    self.min_submit_area, self.clue8_min_submit_area if location == 8 else 0.0):
                self.get_logger().info(f'Clue {location}: seen only from far away - not submitted'
                                       + (' (yet)' if self.submit_held_back_at_end else ''))
                self.held_back[location] = reading[1]
            elif self.submitted.get(location) != reading[1]:
                self.submitted[location] = reading[1]
                msg = String()
                msg.data = f'{self.team_id},{self.team_password},{location},{reading[1]}'
                self.score_pub.publish(msg)
                self.get_logger().info(f'Sent to /score_tracker: {msg.data}')
                self.submitted_pub.publish(String(data=f'{location},{reading[1]}'))

    def other_submitted_callback(self, msg):
        # "location,value" from the other drone's clue_finder
        location = msg.data.split(',')[0]
        if location.isdigit():
            self.other_read.add(int(location))

    def write_table(self):
        with open(os.path.join(self.folder, 'clues_read.csv'), 'w') as table:
            table.write('board,clue type,location,value,vote share,views,image\n')
            for board in sorted(self.boards, key=lambda b: b['number']):
                if board['reading'] is None:
                    table.write(f"{board['number']},,,,,{board['frames']},{board['stem']}.png\n")
                    continue
                clue_type, value = board['reading']
                share = board['votes'][board['reading']] / max(1e-9, sum(board['votes'].values()))
                table.write(f"{board['number']},{clue_type},{clue_reader.KEYWORDS.index(clue_type) + 1},"
                            f"{value},{share:.2f},{board['frames']},{board['stem']}.png\n")

    def build_window(self, images):
        tiles = []
        for name, _ in self.cameras:
            image = images.get(name)
            if image is None:
                tiles.append(np.zeros((240, 320, 3), np.uint8))
                continue
            image = image.copy()
            detection = self.latest_detections.get(name)
            if detection is not None:
                sign_detector.draw(image, detection, 'clue board')
            if name == 'front' and self.latest_landmark is not None:
                kind, _, _, corners = self.latest_landmark
                cv2.polylines(image, [corners.astype(np.int32)], True, (255, 0, 255), 2)
                x, y = corners[0]
                cv2.putText(image, kind, (int(x), max(12, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 0, 255), 1)
            image = cv2.resize(image, (320, 240))
            cv2.putText(image, name, (8, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(image)
        mosaic = np.hstack(tiles)
        read = [f"{b['reading'][0]}={b['reading'][1]}" for b in sorted(self.boards, key=lambda b: b['number'])
                if b['reading'] is not None]
        lines = [self.status or (self.state or ''), 'clues: ' + ('  '.join(read) if read else '-')]
        for row, text in enumerate(lines):
            y = 20 + 20 * row
            cv2.putText(mosaic, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(mosaic, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return mosaic


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = ClueFinder()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    window = WINDOW if node.get_namespace() == '/' else f'{WINDOW} ({node.get_namespace().strip("/")})'
    if node.show_cameras:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    # One thread: ROS callbacks, the camera work and the window all run here
    next_step = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            if time.monotonic() >= next_step:
                next_step = time.monotonic() + node.period
                frame = node.step()
                if frame is not None:
                    cv2.imshow(window, frame)
            if node.show_cameras:
                cv2.waitKey(1)
    except KeyboardInterrupt:
        pass
    finally:
        if node.events:
            node.flush()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
