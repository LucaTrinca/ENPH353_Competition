# Drone 1 speed optimizations

A log of changes made to speed up the first drone's route (`drone_wall_ride`, clues 5 - 8),
with the test results behind each one. Newest at the bottom.

## How it was measured

Every batch is full competition runs (`competition.launch.py`, both drones) in a fresh,
isolated simulation, with all 8 clue boards placed at random inside the competition's
ranges. Times are **sim seconds on the competition timer** (start to stop message). Phase
times come from drone 1's state changes; true positions come from Gazebo's model pose.
5 runs per batch (baseline: 10), so differences under ~3 s are within run-to-run noise.

## Baseline (10 runs)

| | mean | range |
|---|---|---|
| Timer | **106.6 s** | 101.4 - 120.0 |
| Wall rides (south, east, north to the tunnel) | 54.8 s | 46.9 - 58.9 |
| Climb + cross to the plateau | 22.6 s | 20.0 - 24.7 |
| Clue 8 search | 10.2 s | 4.7 - 19.3 |

Clues right: 75/80 (clue 4: 8/10, clue 6: 7/10, everything else 10/10).

## 1. Climb and cross at the same time

**Before:** climb straight up to 2.3 m in front of the tunnel (~12.7 s), *then* fly to the
plateau (~9.9 s).

**Change:** the cross starts once the drone is 1.0 m up and the climb carries on during it.
1.0 m clears the tunnel (0.62 m tall) and is where the optical flow keeps working while
climbing. Until the drone is within 0.1 m of cruise height it is held east of x = 2.8, so it
can't reach the plateau's slope (starts at x ≈ 2.4) too low.

**Problem found and fixed:** the first test batch read clue 8 in only 1 of 5 runs. Climbing
and crossing at once, dead reckoning came up ~1 m short. The cross ended above the plateau's
sloped edge, where the range reading flickers, and the clue 8 search mistook that for the
plateau's far edge and stopped early. (The baseline was already marginal here: 2 of 10 runs
started the search on the edge and got lucky.) Now the cross ends only once the downward
range sensor has had the plateau under the drone for 1 s, carrying on up to 1 m past the
dead-reckoned point if needed. In testing it always found the plateau 0.36 - 0.48 m past
that point.

**Also fixed (unrelated bug found in testing):** pressed nose-first into a wall, the front
range sensor sits *inside* the wall and reads "nothing ahead". The drone then never
recognised the corner and pushed into the east wall for the rest of the run. After a close
reading (< 0.35 m), "nothing" now counts as touching until a real reading returns.

**Parameters:** `cross_climb_altitude` 1.0, `plateau_edge_x` 2.8, `plateau_confirm_time` 1.0,
`cross_overshoot` 1.0.

**Result (5 runs):** timer **95.6 s** (89.7 - 101.8), **−11 s**. Climb + cross 15.7 s
(−6.9 s). Clue 8 5/5. **Kept.**

## 2. Shorter slowdown after a board leaves view

**Planned:** slow down only for boards close enough to read, not every board in view.

**What the data showed:** sightings of drone 1's boards during the wall rides are already
almost all readable size (≥ 1% of the image, or a side-camera view of the board being
passed; clue 7 reads fine at 0.8%). There was little to gain from a size threshold. The
waste was the 1.5 s the drone stayed at cruise speed *after* the last sighting. Boards are
seen ~5 times a second and only 6 of 988 gaps between sightings were over 0.5 s.

**Change:** `board_slow_time` 1.5 → 0.6 s.

**Result (5 runs):** no measurable change. Wall rides 55.6 s against 54.8 s, within noise and
inflated by one run that missed clue 5 (see below). Expected gain is ~1 - 2 s per run.
Kept because reading wasn't affected (clue 5 still got 2 - 4 views when seen).

## 3. Clue 8 search that doesn't stall

**Planned:** fly faster until clue 8 is first seen, then slow down.

**What the data showed:** after change 1, clue 8 is already in view (1.1% of the image)
when the search starts, so "until first seen" gains nothing. The time was lost to a stall
seen in every run: the board's size stayed at ~1.4% for 4 - 5 s while the drone drifted
~0.2 m *back* east (true position) at the plateau's edge. The search used a plain speed loop
at 0.15 m/s, whose push (~0.15 m/s²) is far below the 1.8 m/s² gusts, so a gust plus a
slightly-off velocity estimate stopped it and nothing built up to recover.

**Change:** the search now holds a point moving west, like the cross does: falling behind
means a growing push. The point moves at 0.3 m/s while the board covers under 2% of the
image, then 0.15 m/s for the last part. It never gets more than 0.4 m ahead of the drone.

**Parameters:** `clue8_far_speed` 0.3, `clue8_near_area` 0.02, `clue8_lead` 0.4
(`clue8_speed` 0.15 unchanged).

**Result (5 runs):** clue 8 search **6.2 s** (5.3 - 8.7) against 7.8 s after change 1 and
10.2 s (up to 19.3) in the baseline. Clue 8 5/5. **Kept.**

## Where it stands (changes 1 - 3)

| | Baseline | Now (5 runs) |
|---|---|---|
| Timer, all runs | 106.6 s | 97.4 s (91.4 - 107.9) |
| Timer, runs where clue 5 was read | 106.6 s | **94.8 s** (91.4 - 103.7) |
| Climb + cross | 22.6 s | 15.8 s |
| Clue 8 search | 10.2 s | 6.2 s |
| Wall rides | 54.8 s | 55.8 s |

About **10 - 12 s faster**. All 15 runs after the fixes read clue 8.

## 4. Turn while taking off

**Before:** take off and hover (~2.3 s), then turn 90 deg to face along the south wall on
the spot (~3.4 s), then start riding: ~5.7 s from takeoff to riding.

**Change:** drone 1 spawns facing north, but the south wall runs east. It now turns east on
the way up (from 0.1 m, clear of the ground, at up to 0.9 rad/s). It starts riding as soon
as it's at ride height and within 0.3 rad of east, and the ride finishes the turn. It still
drifts north away from the wall (0.25 m behind the spawn) and holds the wall distance once
the right sensor sees the wall. The spawn pose itself is the course's and can't change.

**Parameters:** `takeoff_turn_altitude` 0.1, `takeoff_yaw_rate` 0.9, `takeoff_ride_yaw` 0.3.

**Result (11 runs):** takeoff to riding **2.1 - 2.5 s** (was ~5.7 s), **about −3.5 s**.
Drone 2 also takes off ~3.5 s sooner, since it waits for drone 1's ride. Timer in the 3
runs where every clue was read: 88.3 - 92.4 s. **Kept.**

## 5. Clue 5 close to the wall, the river, and a steadier takeoff

**Clue 5.** It was missed whenever its board stood less than ~0.62 m from drone 1's line (5 of
20 runs), and a miss also cost clue 6. Renders showed why: riding 0.4 m from the wall at 0.35 m
up, a close board is too low in the left camera's view to be detected at all. Between x -2.3 and
just past where clue 5 is read, drone 1 now rides **0.32 m from the wall at 0.25 m up**. The
closest possible board is then detected and read across 0.4 m of the pass; the farthest
behaves as before. (`clue5_zone`, `clue5_wall_distance`, `clue5_altitude`)

**The river.** The down camera sees the river under the south wall line from x 0.3 to 2.9 (pale
grey-blue water; grass and road read 0%). Reaching it now triggers the step-out to clue 6's line
if clue 5 hasn't already, and resets x there: dead reckoning was 0.4 - 0.7 m behind at that point.
It replaces the dead-reckoned x 2.5 fallback, which stepped out 0.8 m too late after a missed
clue 5. (`river_trigger`, `river_start_x`, `river_fraction`, `river_confirm_time`)

**Takeoff.** A gust at liftoff carried drone 1 0.6 m north-west, to 0.15 m from drone 2, in 3 of
~13 runs: below 0.15 m the IMU's velocity was ignored, so the drift went uncorrected. It is now
tracked from 4 cm up (accelerations capped at 3 m/s^2 there, so the liftoff jolt can't read as
motion), and the takeoff holds a point instead of only damping its speed.

**Result (5 runs): 40/40 clues right**, clue 5 included at y -1.81 and -1.74; timer 85.8 - 95.6 s;
takeoff to riding 1.1 - 2.3 s.

## 6. Full speed down the east wall, quicker corner turns

**East wall.** It has no boards for drone 1 to read, so it no longer slows down for boards in
view. Once on its line (within 0.2 m of the wall distance, was tighter) it rides at
**1.5 m/s**. (`east_wall_speed` 1.5, `on_line_tolerance` 0.2)

**Turns.** The ride now takes over once the heading is within 0.3 rad of the new wall
(it finishes the turn while moving) instead of settling within 0.05 rad, and turns at
0.9 rad/s. (`turn_ride_yaw` 0.3, `turn_yaw_rate` 0.9)

**Problem found and fixed:** in the first batch, clue 5 was missed once: the wider on-line
tolerance let the drone hurry through the clue 5 zone before it had settled close to the
wall and low. In the clue 5 zone "on its line" now needs to be within 0.08 m of 0.32 m and
within 0.04 m of 0.25 m up.

**Result (5 + 5 runs):** east wall **5.6 - 7.6 s** (was 9.1 - 13.5), each turn **1.5 - 1.6 s**
(was 3.3 - 3.4), timer 81.5 - 95.0 s (mean ~85). With clue 5 at its worst-case place
(y -1.84) in all 5 runs after the fix, clue 5 was read every time. **Kept.**

## 7. Climb while backing off from the tunnel

**Before:** after touching the tunnel, back off 0.5 m east and 0.5 m south and settle (3 - 6 s),
then climb straight up to 1.0 m at 0.2 m/s (~4 s), then start the cross.

**Change:** the climb starts during the back-off, once the drone is 0.2 m off the tunnel
(pressed against it, friction can stall the climb). Below 1.0 m it climbs at **0.4 m/s**: the
optical flow isn't used while climbing at that height anyway (its limit there is 0.15 m/s).
If it reaches the back-off point already 1.0 m up, it goes straight into the cross.
(`low_climb_rate` 0.4, `back_off_climb_distance` 0.2)

**Tried and dropped: climbing faster above 1.0 m** (0.3 m/s instead of 0.2, with the flow's
limit raised to match). The cross took no less time, because its horizontal speed
(0.3 m/s) sets how long it takes, and dead reckoning drifted ~0.8 m south during it.
The range sensor then didn't find the plateau in 4 of 5 runs, the clue 8 search flew past
the board, and drone 1 read clue 8 in only 2 of 5 runs. `high_climb_rate` stays 0.2.

**Result (5 runs):** back-off + climb **2.8 - 3.6 s** (was 7.0 - 10.1), **about −5 s**. The
separate climb step was skipped in 4 of 5 runs. Drone 1 read clue 8 in all 5. Timer
75.5 - 92.9 s (mean 82.0); 75.5 - 86.9 s (mean 79.2) leaving out one run that lost ~10 s at
takeoff (see below). 39/40 clues (drone 2 missed clue 4 once). **Kept.**

## Tried, not kept: reading clue 8 from further away

Stopping the clue 8 approach at 2% of the image instead of 3% (about 1.3 m from the board
instead of 1.0 m) with a 1.5 s hold instead of 3 s saved ~5 s (timers down to 70 - 71 s).
Shrunk test images suggested 2% was enough (letters ~6.5 px; 34/34 right from 1.5% up), and
ordinary words did read right in flight. But with look-alike characters the reads went wrong:
`D0O8B QO` read as `D0O8B QQQ`, `O0DQ 8B8B` as `O0QQ 8B8B`. The same clue sets at 3% read right
(views of `O0DQ 8B8B` at 1.7% read as garbage). A wrong clue 8 costs more than 5 s, so 3% and
3 s stay. Test clue sets with look-alike characters (0/O/D/Q, 8/B, 1/I/L, 5/S, 2/Z, M/N/W/V)
are worth using for any change to how boards are read.

Clue values are now at most **11 characters** (course rule). The banner template cuts a 12th
character in half, so the reader can't be relied on for it; `random_clues.py` now makes 1 - 11.

## 8. Higher-resolution front camera: read clue 8 where it's first seen

**Change:** the front camera is now 1280 x 960 instead of 720 x 480 (same 60 deg width), on
both drones. Letters come out 1.78x bigger, and the 4:3 image sees ~3 deg higher (clue 8
stays in view from ~2.4 m instead of ~1.8 m). Drone 1 now stops for clue 8 when it covers
**0.8%** of the image (letters ~8.6 px, as big as at the old 3% stop) and holds **1.5 s**
instead of 3. That is about where the board is first seen, so in practice it stops as soon as it
reaches the plateau. Drone 2 keeps 3% and 3 s (set in `drone2.launch.py`); its clue 8 position
fix now uses the new image size. (`clue8_stop_area` 0.008, `clue8_near_area` 0.006,
`clue8_dwell` 1.5)

**Result (5 runs: the 3 look-alike clue sets and 2 random ones): 40/40 clues right.** Every
clue 8 read with 100% of the vote, at 1.2 - 1.6% of the image: `D0O8B QO`, `O0DQ 8B8B` and
`MNWM 1I5S Z` included, which the 2% stop at 720 x 480 got wrong. The clue 8 search took
**~0.05 s** (it already had the board big enough on arriving; once it had to look around for
1 s), against 5 - 8 s. Timer **65.3 - 77.6 s (mean 73.3)**. The cameras still ran at 4.2 - 4.8
frames a second (5 asked). **Kept.**

## 9. Clue 6 and clue 8 read from further away (1280 x 960 camera)

**Clue 6:** on its line, drone 1 now stops when the board covers **1.2%** of the front image
(~2 m away; was 3%, ~1 m) and holds **1.5 s** (was 3). The detour from stepping out to back on
the wall: **~4.6 - 9.5 s** (was ~12.5).

**Clue 8 during the cross:** once at cruise height, if clue 8 covers 1.2% of the front image it
is read right there instead of after reaching the plateau (`clue8_in_cross`). The clue 8
stop is now 1.2% everywhere: at 0.8% (first tried) the views were 0.8 - 1.1% and `D0O8B QO`
read as `D0O8B QOQ`.

**Problem found and fixed:** the sharper front camera reads clue 5 ~2 m before the drone
reaches it. That read started the clue 6 step-out early, into clue 5's board and trees (clue 6
lost, 25 s). Now only the left camera's read (as the drone passes clue 5) starts the step-out.

**Tried in renders, not built: reading clue 6 from the wall line.** Riding low over the river,
the board on the bank is above the camera: with the camera tilted 34 deg down, it is above the
image from 1.9 m out, clipped at its top-left corner at 1.6 m and off its left edge closer in
(read in 1 of 16 rendered views). Stepping out onto the board's line puts it straight ahead.

**Result (5 runs: 3 look-alike clue sets, 2 random): 40/40 clues right**, drone 1 reading every
hard clue 8 word itself. Timer **63.3 - 74.3 s (mean 69.8)**, from ~73 s. **Kept.**

## 10. Faster over the river (clue 6 to the east corner)

**Before:** from stepping out for clue 6 to the east corner took 13 - 17 s. It crept along clue
6's line at 0.25 m/s (not moving forward at all until on the line), slid back to the wall at
the board-reading speed (0.35 m/s), then rode to the corner at 0.8 m/s as if boards were still
coming (7 - 8 s for the last ~3.8 m).

**Change:** east at 0.2 m/s while stepping out (`clue6_step_speed`), 0.5 m/s along the line
(`clue6_speed`; it stops ~2 m short of the board, so coasting a little only gives bigger views).
After clue 6 there are no boards left on the south wall: back to the wall diagonally at
0.8 m/s, then **1.5 m/s** to the corner (as on the east wall). The corner counts as reached
within 0.12 m and 0.15 m/s for 0.3 s (was 0.08 m, 0.1 m/s, 0.5 s): arriving at 1.4 m/s in
gusts, one run overshot to 0.30 m and the tighter check kept restarting for 8 s. The corner's
position reset uses the measured ranges, so the slack costs no accuracy.

**Result (5 + 5 runs, look-alike and random clue sets): 80/80 clues right.** Step-out to the
corner **9.8 - 11.5 s** (was 13 - 17). Timer **54.2 - 69.7 s (mean ~61)**, from ~70 s. **Kept.**

## Drone 2: faster to the two corners

**After clue 2** (up the west wall to the north-west corner): 0.8 m/s instead of 0.4
(`corner_speed`), easing into the stop faster (speed = 1.2 x distance left instead of 0.8,
`stop_gain`). The stop is measured by the front range on the north wall, so it's as exact as
before. **3.6 - 7.2 s** (was 5.9 - 8.9; it depends on where clue 2 is).

**After clue 3**: the short hop back to the north wall line now ends 0.25 m short of it
(`back_north_tolerance`; clue 3's board is behind by then and the north ride's wall holding
does the rest): **2.0 - 2.3 s** (was 3.0 - 3.4). East along the north wall to the cliff at
1.0 m/s instead of 0.5 (`north_ride_speed`): **5.1 - 5.6 s** (was 9.6 - 10).

**Problem found and fixed:** braking from 1 m/s with the faster ease-in overshot the cliff in
2 of 5 runs. The cliff face is sloped: pressed against it, the front sensor sees over its top
(~3.7 m), so the drone pushed on into it (one watchdog recovery; one 30 s timeout, its x
estimate dragged 2.6 m west by the same reading). Now: gentler braking at the cliff only
(`cliff_stop_gain` 0.8), a latch (been within 0.25 m of the stop, then the reading jumps far =
at the cliff), and no front-range x corrections more than 0.3 m off the estimate once there.

**Result (5 runs after the fix):** no overshoots or recoveries on the route; drone 2 about
**7 s quicker** to clue 4.

## Drone 2: quicker turns, past clue 3 quickly, shorter holds

- Corner turns (north-west corner, south at the cliff) at 0.9 rad/s (was 0.6), done within
  0.1 rad held 0.15 s (was 0.08 rad, 0.3 s).
- The hops along the north wall and down to clue 3 ease in faster (`stop_gain` 1.2) and
  count as arrived within 0.1 m.
- The hop down to clue 3 ends once the board covers 3% of the front image (`clue3_read_area`;
  it is read 0.12 - 0.23 m before the viewing point, at 5 - 10% of the image), then a 1.0 s hold
  (was 2.5).
- Holds at clues 1, 2 and 4: 1.2 / 1.5 / 1.5 s (were 2.5 / 3 / 3); with the 1280 x 960 camera
  these boards cover 5%+ of the image, letters 20+ px.
- Along the cliff to clue 4 at 0.25 m/s (was 0.15).

**Result (5 runs, look-alike and random clue sets):** clues 1 - 4 read right whenever seen.
Takeoff to clue 4 done **52 - 63 s** in 4 of 5 runs (was ~66 - 79). The turn south at the cliff
(115 deg) didn't get quicker: most of it is the turning itself.

**Also from that batch (drone 1):** clue 8 is now read at **1.6%** of the image (`D0O8B QO`
read right only sometimes at 1.2 - 1.3%), and the clue 5 zone starts at estimated x -3.5
(was -2.3): the estimate once lagged ~1.5 m and the zone began past clue 5.

## 11. Takeoff drift, clue 8 submissions, drone 2 lands after clue 4

**Takeoff drift (drone 1).** True poses showed drone 1 moving north at ~0.7 m/s during takeoff
in *every* run, 2 - 3 m from the south wall after 4 - 5 s, while its estimate barely moved
(3 runs in ~20 then missed clue 5). Until 4 - 5 cm up the IMU velocity is held at zero (the
liftoff jolt isn't motion), but the takeoff was already pushing toward its point 0.12 m north:
speed gained there is never seen (afterwards the IMU only senses changes, and the optical
flow is off while turning, then finds little texture near the start). Now there's **no
horizontal push until the drone is off the ground**, and a lost wall is searched for at
**0.3 m/s** (was 0.15; drone 2 keeps 0.15). Over 15 runs since: within 0.3 m of the line in
most, but still 1.4 - 2 m off in 4 (wind near the ground, uncorrected below 0.15 m, is the
likely cause); clue 5 was read in all 15.

**Clue 8 submissions.** Drone 1 approaches clue 8 at 0.5 / 0.3 m/s (was 0.3 / 0.15): it now
stops ~1.4 m away, and the search took 7.6 s at the old speeds (now 2.5 - 5.2 s). It only
submits clue 8 from a view of 1.5%+ of the image (`clue8_min_submit_area`): a 1.2% view
was once submitted as `D0O8B QQQ` before the right reading 7 s later. A reading held back
that way is still sent when the drone is done if nothing better came
(`submit_held_back_at_end`; it once read clue 8 right at 1.4% and then lost the board).

**Drone 2.** With the 1280 x 960 camera it read a far board (0.3% of the image, one view) as
clue 8 `GOCX28RER6` and submitted it after drone 1's right answer. clue_finder now has
`min_submit_area` (drone 2: 1%) and `other_submitted_topic`: drone 1 announces what it
submits on `drone/clue_submitted`, and drone 2 doesn't submit those. Then, since drone 1 reads
clue 8 every run, **drone 2's clue 8 trip is switched off**: it lands after clue 4
(`submit_locations` [1, 2, 3, 4] in `drone2.launch.py`; the C8 code was later removed in the repo cleanup).

**Result (25 runs, look-alike and random clue sets): 199/200 clues right** (the miss: before
the held-back fallback). Timer **59 - 70 s** (mean ~63).

## Where it stands (changes 1 - 11)

| | Baseline | Now |
|---|---|---|
| Timer | 106.6 s | **~63 s** (59 - 70) |
| Takeoff to riding | ~5.7 s | 2.2 - 2.4 s |
| East wall + 2 turns | ~16 s | ~9 s |
| Tunnel to clue 8 read | ~34 s | ~14 s |

## Open issues found while testing (not fixed)

- **Takeoff drift, what's left** (see step 11): 1.4 - 2 m in about 1 run in 4, and once drone 1
  drifted 0.4 m west into the waiting drone 2 and sat against it for 4 s. Measuring the drift
  during takeoff (the front range faces the north wall then) would be the next step.
- **Takeoff into the south-west corner.** In 1 of the last 5 runs a gust at liftoff pushed
  drone 1 0.35 m west, into the corner of the west and south walls. Pinned there it didn't
  turn or move for 10 s, until the watchdog backed it out (~10 s lost).
- **The cross still ends south of the plateau sometimes.** In ~5 of 15 runs (before and after
  change 7) the range sensor didn't confirm the plateau, because dead reckoning was ~0.6 m
  north of the truth. The clue 8 search still found the board, but took ~2 s longer.
- *(Mostly fixed in step 11.)* **Bigger takeoff drift** (2 of ~15 runs before the fix). In 1 run a gust carried drone 1 1.4 m north-east within 2 s of
  liftoff, unnoticed by its estimate; it then rode the south wall ~1.9 m out (past the side
  sensors' 1.5 m range) and never saw clue 5. A search for the wall when the right sensor sees
  nothing (as drone 2 does) would catch this.
- *(Not a drone problem.)* **Clue 4 missed at y 0.46 - 0.52.** Not the oak: renders show the
  board in clear view and detected from the cliff ride. In the test worlds the truck drives
  toward its first waypoint (-2.0, 0.5) along y ~0.5, runs into a board standing in that lane
  and stays pressed against it; recorded frames of a miss show the truck against the board,
  which then isn't detected (about half the runs with the board there). The truck won't be
  in the way in the competition.
- **Drone 2 took clue 3's board for clue 2** in 1 run: right after clue 1 it saw a board ahead
  (clue 3's, 3.4% of the image) and stopped to face it, so the real clue 2 was never read.
- **Clue 6 missed once** in 10 runs after a close-up clue 5 read (step-out right after
  clue 5, board at x 3.12).

- *(Fixed in step 5.)* **Clue 5 is missed when its board is placed close to the wall.** If the board ends up less
  than ~0.62 m from the drone's wall line (board y below about −1.75, depending on the
  drone's wobble), it doesn't fit in the side camera and is never seen. That happened in 5 of
  20 test runs; it never happened in the baseline batch only because no board landed that
  close. A miss also costs clue 6 and ~14 s, because the clue 6 trip then starts from the
  dead-reckoned fallback and usually misses. A likely fix is riding ~0.1 m further from the
  south wall until clue 5 is read.
- **Rare snag at the pond's edge** (true x ≈ 1.25, y ≈ −2.2) while stepping out for clue 6:
  one watchdog recovery in 15 runs (~8 s lost).
- The wall rides themselves (~55 s) are now the biggest phase. The next candidates there are a
  quicker speed response (`speed_kp`), a wider on-line tolerance, and faster corner turns.
