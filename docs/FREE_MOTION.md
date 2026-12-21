# V3 • Does tracking moving FUEL help us collect it?

We kept the [V2 pickup scorer](STRESS_PICKUP.md) frozen. It already estimates pickup from the approach, and increasing the parameter count would mix two questions. How well do we know where the ball is going? Once we know that, do we pick a better route?

The new pieces live in [World-State](https://github.com/Antigro09/FRC-World-State/blob/main/docs/MOTION.md) and [the planner's desktop experiment](https://github.com/Antigro09/1086-On-The-Fly-A-Star/blob/main/tools/live-sim/FREE.md). The offline Python predictor and deployed interfaces are unchanged.

1. Capture-time XY history feeds the motion fit. It estimates velocity, slows the forecast toward rest and grows an uncertainty allowance. A possible hit from another robot widens the allowance further in simulation.
2. A* generates timed approaches. For each ball we sample its projected position along each proposed approach. Relative speed includes the ball's velocity. The same 12 features feed the 32-unit tanh network. The probability is discounted for uncertainty, then summed across pieces. The second approach considers only the expected remainder.
3. Traffic can interrupt the chosen approach. A confirmed pickup retires the ball. A miss leaves it available for reassessment.

Across 200 paired free-motion layouts V3 collected 1.52 more pieces at 15 s than the two-axis V2 baseline. Evasion alone was effectively tied with V3 at that checkpoint. The 300 ms position error on rolling pieces fell from 49.6 to 37.7 cm. On stationary pieces it rose from 5.4 to 6.6 cm. About 70% of rolling forecasts during misses fell inside their estimated allowance. This is too uncertain to trust for blind intake.

Next experiment first calibrates drag, velocity onset, contact probability and camera noise on [separate real sessions](https://github.com/Antigro09/Custom-Vision/blob/main/docs/MOTION.md). Keep a stationary hypothesis alongside the rolling one. If the residuals still show predictable structure, test a small learned correction on top of the dynamics with separate axes for speed, occlusion and collision. Compare against evasion alone on unused layouts, and hold out entire recording sessions. Measure stationary drift, speed error, forecast coverage, pickups and stops before scaling the scorer.

## V4 follow-up

[Controller changes, full paired results, stop audit and AdvantageScope instructions](https://github.com/Antigro09/1086-On-The-Fly-A-Star/blob/main/tools/live-sim/V4.md)

We changed the state estimate and traffic response around the frozen scorer. The FUEL fit compares a stationary center with short decelerating rolls. In simulation, a predicted bumper crossing also contributes a partial push. For opponent motion we estimate short turns and increase the reserve for uncertain future positions.

On a fresh 200-layout set, matched 300 ms position RMSE fell from 6.48 to 4.00 cm for stationary pieces and from 39.28 to 31.03 cm for rolling pieces. V3 drove for this test. Comparing these numbers directly with the earlier V2-driven test would mix scenes and observation histories.

Traffic guards went from 91 to 30. Tracking alone still gave 91. Avoidance alone gave 37 and the best mean final pickup count. With both changes the first 15 seconds cost us 0.525 pieces on average and timeouts rose from 38 to 93. This is why I'd measure escape routes, repeated replans and time spent yielding before making the pickup network larger. The [robot recording plan](https://github.com/Antigro09/Custom-Vision/blob/main/docs/ROBOT-STEREO.md) covers what the simulator cannot measure.
