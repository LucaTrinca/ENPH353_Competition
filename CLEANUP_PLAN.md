# Cleanup plan (Phase 1 audit; Phase 2 done - results at the end)

**Approved ("clean up looks good"): all of sections 1 and 2; section 3 as suggested (keep teleop, training script [fix its path], RViz viewer, lint tests for now, OPTIMIZATIONS.md, clue test tools; check common_properties.xacro).**

Edit this file to approve, reject or move items. Mark each item **[x]** to approve its
removal, or leave **[ ]** to keep it. Phase 2 only touches items marked [x].

## Context and assumptions (correct these if they're wrong)

- **Competition entry point:** `ros2 launch controller_pkg competition.launch.py`, which
  includes `drone2.launch.py` (drone 2) and `drone_wall_ride.launch.py` (drone 1). The
  simulation itself is the course's `my_robot.launch.py`, which loads our drone model
  (`my_robot_pkg/urdf/my_robot.urdf.xacro`) and the plugin `drone_plugins`.
- **Protected:** `2026_competition/` (the course's code: not audited, except the two local
  test-tool changes listed under Needs Review); `~/2026_competition_ws/sim_tests/` (my test
  harness, outside the repo).
- **Verification after each batch:** `colcon build` (all 3 team packages) + a robot
  description parse check + a short test batch in the isolated sim (both drones finish,
  8/8 clues read).

### What the competition actually runs

```
competition.launch.py
├── drone_wall_ride.launch.py
│   ├── drone_wall_ride   (drone_wall_ride.py → course_map.START, imu_utils, lane_follower.PID, optical_flow)
│   ├── clue_finder       (clue_finder.py → clue_reader [CNN: models/clue_chars_cnn.onnx], sign_detector)
│   └── parameter_bridge  (config/drone_sensors_bridge.yaml)
└── drone2.launch.py
    ├── drone_west_ride   (drone_west_ride.py → drone_wall_ride.DroneWallRide)
    ├── clue_finder
    ├── parameter_bridge  (config/drone2_bridge.yaml)
    ├── robot_state_publisher + ros_gz_sim create (my_robot_pkg/urdf/my_robot.urdf.xacro)
my_robot.urdf.xacro → common_properties.xacro, drone.urdf.xacro → drone_gazebo.xacro → drone_plugins
```

Everything else in `controller_pkg` is reachable only through its own launch file or its
own `console_scripts` line in `setup.py`.

---

## 1. Safe to Delete (unreachable from the competition)

Nothing that survives references these. Their only references are their own launch file,
their `setup.py` console-script line, each other, and README text.

| | Item | What it is | Size |
|---|---|---|---|
| [x] | `controller_pkg/drone_time_trial.py` + `launch/drone_time_trial.launch.py` | Early open-loop drone time trial (fixed acceleration sequence) | 1 file + launch |
| [x] | `controller_pkg/time_trial_controller.py` + `launch/time_trial.launch.py` | Road-following controller for the old **car** robot | 1 file + launch |
| [x] | `controller_pkg/drone_road_follower.py` + `launch/drone_road_follow.launch.py` | Drone that follows the road with the down camera (earlier approach) | 489 lines + launch |
| [x] | `controller_pkg/drone_position_hold.py` + `launch/drone_position_hold.launch.py` | Hover-in-place test node | 320 lines + launch |
| [x] | `controller_pkg/drone_sign_tour.py` + `launch/drone_sign_tour.launch.py` | Earlier "fly to every sign" approach | 417 lines + launch |
| [x] | `controller_pkg/wind_estimator.py` | Only imported by `drone_road_follower` and `drone_position_hold` | 1 file |
| [x] | `lane_follower.py`: classes `LaneFollower`, `DownwardRoadDetector` | Only used by the road-following nodes above (`PID` in the same file **stays**: drone 1 uses it) | ~220 of 258 lines |
| [x] | `course_map.py`: `SIGNS`, `sign_position`, `view_point`, `sign_tour`, `DETOURS`, … | Only used by `drone_sign_tour` (`START` **stays**: drone 1 uses it) | most of the file |
| [x] | `my_robot_pkg/urdf/car.urdf.xacro`, `mobile_base_gazebo.xacro`, and the `robot_type` car branch in `my_robot.urdf.xacro` | The original differential-drive car model; the drone is the default and only robot used | 2 files + 4 lines |
| [x] | `setup.py` console-script lines for the removed programs | | 5 lines |
| [x] | Duplicate `team_id`/`team_password` blocks in the launch files above | Go with their launch files | |

## 2. Unused Features (wired-in bloat)

Still connected to the competition code, but obsolete or switched off. Removing these
touches files that stay, so each would be its own small batch.

| | Item | Status | Notes |
|---|---|---|---|
| [x] | **Drone 2's clue 8 trip**: `C8_*` states, `start_clue8`, `clue8_*` geometry (`CLUE8`, `FRONT_FOCAL`, …), landmark callbacks in `drone_west_ride.py`; the landmark (board back / windsock) detection in `clue_finder.py`; the C8 entries in `drone2.launch.py` | Off since you cancelled it (`'clue8': False`) | Largest item: several hundred lines. Removing it makes turning it back on impossible without git history |
| [x] | **Drone 2's old clue 4 "slide" route** (`TO_LOOP`, `BOTTOM`, `TURN4`, `SLIDE`, `CLUE4_HOLD`, `servo_clue4`, `slide`, right-camera use at clue 4) | Replaced by the cliff route (`clue4_route: 'cliff'`) | ~150 lines; the cliff route reads clue 4 in every run where the truck isn't parked against it |
| [x] | **HOG + SVM clue reader**: `models/clue_chars_svm.yml` (**18 MB**, 96% of the repo's size) and the `.yml` branch in `clue_reader.py` | The CNN (`clue_chars_cnn.onnx`, 0.7 MB) is the default | Biggest size saving |
| [x] | `test_climb` parameter (`drone_wall_ride.py`) | Testing shortcut: climb right after takeoff | |
| [x] | `tunnel_and_clue8` parameter (`drone_wall_ride.py`) | `false` = stop at the north-east corner (testing) | |
| [x] | `clues_3_4` parameter (`drone_west_ride.py`) | `false` = stop after clue 2 (testing) | |
| [x] | `drone/flow` debug topic (`drone_wall_ride.py`) | Only read by my test logger | Harmless, small |
| [x] | `record_interval` (`clue_finder.py`) | Raw-frame recording, debugging only | Useful when diagnosing |

## 3. Needs Review (ambiguous)

Tools or files static analysis can't call unused.

| | Item | Why ambiguous | My suggestion |
|---|---|---|---|
| [ ] | `drone_teleop.py` + `launch/drone_teleop.launch.py` (+ `python3-tk`, `python3-pil` in `package.xml`) | Manual keyboard flying: not used by the competition, but handy for testing | Keep, or delete if you don't use it |
| [ ] | `train_clue_reader.py` | Retrains the clue-character model (output `clue_chars_cnn.onnx`); has a hard-coded `~/2026_competition_ws/...` path | Keep if you might retrain; fix the path either way |
| [ ] | `my_robot_pkg/launch/display.launch.xml` + `rviz/urdf_config.rviz` | RViz model viewer, not used by any launch | Keep (debug) or delete |
| [ ] | `controller_pkg/test/` (ament copyright / flake8 / pep257 tests) | Standard ROS boilerplate; probably fail today (long lines, no copyright headers) | Delete, or fix later |
| [ ] | `OPTIMIZATIONS.md` | Development log, not code | Keep (useful for the report) |
| [ ] | `2026_competition/.../clueboard_generator.py` (`CLUES_URL` override) and `random_clues.py` | Our test tooling inside the course's code | Keep: needed for random/hard clue tests |
| [ ] | `common_properties.xacro` | Included by the drone model; may only hold the car's materials | Check in Phase 2 before touching |

---

## Competition readiness (for Phase 3, not deletions)

You asked for an easy competition start. Things I found:

1. **Team ID and password are placeholders** (`'TeamFizz'`, `'pass1234'`), set separately in
   `drone_wall_ride.launch.py` and `drone2.launch.py`. Every clue submission and the timer
   use them. Proposal: one launch argument each in `competition.launch.py`, passed to both
   drones, e.g. `ros2 launch controller_pkg competition.launch.py team_id:=... team_password:=...`,
   or one small config file you edit once.
2. **One start command:** a `run_competition.sh` at the repo root that sources ROS and the
   workspace and runs the competition launch (with a reminder if the sim isn't running), plus
   a short "Competition day" section at the top of `README.md`.
3. **Camera windows and photos:** `show_cameras` opens OpenCV windows, and every read board is
   saved to `~/drone_images`. Decide whether you want either on competition day (both are one
   parameter).
4. **README:** sections describing the removed programs would be trimmed along with them.

## Expected result if everything in sections 1 and 2 is approved

- `controller_pkg`: 18 → ~11 Python modules, 9 → 3 launch files, ~6,300 → ~3,700 lines
- Repo size: ~20 MB → ~1.5 MB (the SVM model)
- Competition behaviour unchanged (verified by a test batch after each removal batch)

---

## Phase 2 results (done)

Each batch was built clean (old build/install folders removed), import-checked, and flown
in the isolated test sim (both drones, scored against the clue set used) before the next.

| Batch | Removed | Sim check |
|---|---|---|
| 1 | 5 old programs + launch files, `wind_estimator.py`, their `setup.py` lines | CA: 8/8, 8/8 (with batches 2 - 4) |
| 2 | `LaneFollower`, `DownwardRoadDetector` (`PID` kept); `course_map.py` down to `START` | CA |
| 3 | car model (`car.urdf.xacro`, `mobile_base_gazebo.xacro`, `robot_type`); drone model output identical | CA |
| 4 | SVM reader + 18 MB model; training script's banner path fixed | CA, then CB after a fix (below) |
| 5 | drone 2's clue 8 trip; landmark detection and `final_states` in `clue_finder`; C8 launch entries | CB: 63.0 s 8/8, 62.0 s 8/8* |
| 6 | drone 2's slide route; its right-camera use and bridge entry | CC: 63.9 s 8/8, 59.9 s 8/8 |
| 7 | `test_climb`, `tunnel_and_clue8`, `clues_3_4`, `drone/flow` topic, `record_interval` | CD: 63.6 s 8/8, 62.8 s 8/8 |
| docs | README / OPTIMIZATIONS text for the removed programs and options | - |

\* CB2's clue set (random13) predates the 11-character limit; 3 of its values are 12
characters and were read correctly up to the 11th.

**Problem found and fixed:** batch 4 removed the reader's `kind` attribute, which
`clue_finder`'s start-up log line still used. The error was caught after the reader was
created, so clues were still read, but the log said "Clue reader disabled". Fixed by
changing that log line (no logic change); CB onward shows "Clue reader: CNN model ...".

**Final check (CE, 5 runs: hard1 - 3, random11 - 12):** 64.9, 63.6, 64.6, 63.3, 58.4 s;
39/40 clues; no errors in any log; drone 2 landed every run. The miss (CE5, clue 4) is a
flight issue the cleanup didn't touch: drone 2 overshot into the cliff at the end of
NORTH_RIDE, was pushed ~1.7 m west while turning south, and rode the cliff line 1.4 m off
(see Open issues).

**Result:** `controller_pkg` 18 -> 12 Python modules, 9 -> 4 launch files, ~6,300 -> ~4,100
lines; repo (without the course) ~20 MB -> 1.7 MB. `drone_west_ride.py` 1,186 -> ~770 lines.

### Open issues (not cleanup)

- Drone 2 at the cliff: overshoot at the end of NORTH_RIDE plus a push during TURN_SOUTH can
  leave it riding a line far from the cliff (its left range then sees nothing). A guard
  (no cliff in the left range -> re-find it before riding south) would catch it.
- Drone 2 occasionally reads clue 3's board as clue 2 (earlier batches).
- The reader still allows 12 value characters; the limit is now 11 (harmless).
