# Arm B (BallKick v3 recipe, target 0.50 m/s): evaluation plan (committed BEFORE any evaluation, 2026-12-29)

Order: Dillon (relayed by the coordinating agent), H1V3-MSG-61 (2026-12-29). Target LOCKED at 0.50 (the 0.45 / 0.60 fallbacks only with
Dillon's approval). Six acceptance bars LOCKED. Report numbers with denominators and pass/fail per bar, with no
summary verdict: Dillon calls it. The scored 3b battery (seeds 3400-3699) waits for Dillon's go after this.

## Training (running)

`MICRODUCK_BALLKICK_V3=1 MICRODUCK_BALL_TARGET_SPEED=0.50`, plain resume from v3 right
`2026-11-22_14-22-48_v3_right_ft/model_1875.pt`, +750 iterations to 2625, saves every 125, 4,096 envs, GPU0.
Run `logs/rsl_rl/ball_kick_v3_right/2026-12-29_19-21-30_armB_t050/`, log `logs/training/armB/armB_t050_chunk1.log`.

## Protocol (v3's, 2026-11-22, with one change)

**The change:** VelStand 4250 with the neck clip (`MICRODUCK_NECK_CLIP=1`) is used in place of v3's round 3. 4250 is
today's soccer stack and what 3a/3b run on. v3 right 1875 is rerun as a reference under this same protocol, so the
comparison is like for like.

PrecisionStep v2 throughout. Mission and battery seeds are v3's protocol seeds: this is the kick acceptance protocol,
reused as for v2 and v3; it makes no supervisor claim.

**Stage 1: sweep every checkpoint** (2000, 2125, 2250, 2375, 2500, 2624 -- the final save is model_2624, not 2625 -- and the v3 1875 reference):
- uncalibrated missions, 2 x 30 (seeds 0 and 1; stance 0, aim offset 0): kicked, drift (median direction), direction
  std, peak ball speed;
- sideways sweep: `KICK_LATERAL_SHIFT` -8 / -4 / 0 / +4 / +8 mm x 20 missions (seed 7). Kick direction regressed on
  the TRUE sideways placement gives the sensitivity in deg/mm, with R^2 and a 95% CI (v3's `report.py` method).

**Checkpoint pick (rule fixed now):** among the checkpoints with uncalibrated peak speed median in 0.65-0.85 m/s and
sensitivity <= 0.16 deg/mm, the lowest sensitivity. Ties go to the earlier checkpoint. If none qualify, STOP and
report to Dillon (no fallback target without his approval).

**Stage 2: the finalist, against the six locked bars.** Calibration: aim offset = minus its uncalibrated drift,
stance 0, as for v3.

| # | Bar (locked) | Measured on |
|---|---|---|
| 1 | Peak ball speed median 0.65-0.85 m/s | 2 x 30 calibrated missions (seeds 0, 1) |
| 2 | Sideways sensitivity <= 0.16 deg/mm | Stage 1 sideways sweep (100 missions) |
| 3 | Direction std <= 2.4 deg; calibrated median within +-2 deg | 2 x 30 calibrated missions |
| 4 | Missions 60/60 kicked with 0 falls; batteries (standing / handoff / push 1.0 s / push 3.5 s) >= 49/50 each | Calibrated missions; `kick_battery.py` 50 each, `--target 0.50`, prestand/handoff VelStand 4250 |
| 5 | Stage 3a triple goal, calibrated: >= 90% in the chosen zone at 0.8 m | 3a battery unchanged, `KICK_AIM_OFFSET_DEG` = calibration; fresh seeds **4300-4599** (300 shots; 1.2 m reported, no bar) |
| 6 | 3b development set, goalie unchanged: scoring rate inside 20-80% | `goalie_1v1.py`, seeds 3900-3939 (40 shots), locked counting |

Also reported: peak speed against the target (ratio), balls over 1.6x, ball travel, falls anywhere, and 3b
positioning / own-goals / unforced falls / ghost contacts.

## Not done here

No scored 3b battery (seeds 3400-3699 untouched). No config or default change: the soccer default stays v3 until
Dillon decides. No vault push. A viewer check for Dillon follows the numbers.
