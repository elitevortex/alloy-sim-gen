# Video script (2:45)

```text
VIDEO SCRIPT (2:45)

[0:00] VISUAL: Dark footage of an empty road at night. Slow push-in.
VO: March 2018. Tempe, Arizona. A woman walks her bicycle across a dark street. An autonomous test vehicle spots her six seconds before impact—plenty of time to stop. 

[0:10] VISUAL: Hard cut to black. Subtle ambient hum.
VO: It didn't. Because the system wasn't programmed to recognize a pedestrian outside a crosswalk. Elaine Herzberg became the first person killed by a self-driving car.

[0:20] VISUAL: Text on black: "Nobody wrote that scenario down."
VO: Nobody wrote that scenario down.

[0:25] VISUAL: Cut to the team on camera. Quick cutaways: sidewalk delivery robot, warehouse arm, delivery drone.
ON CAMERA: That isn't just a self-driving car problem. It’s the fundamental bottleneck of all robotics. Companies have petabytes of routine data, but robots don't fail on routine tasks. They fail on the edge cases—the weird, unpredictable moments engineers never thought to test. You can't protect against a scenario you never imagined.

[0:45] VISUAL: Title card: "Robots fail where no one thought to look."
ON CAMERA: So, who imagines the rest?

[0:50] VISUAL: Title card with project name. Animated flow: Players -> Set Realistic Traps -> Automated Fairness Check -> Validated Edge-Case Dataset.
ON CAMERA: Everyone else. We built a platform that turns adversarial robotics testing into a competitive game. Players try to break a robot's AI by designing tricky, realistic scenarios in simulation. 

[1:05] VISUAL: Highlight the "Automated Fairness Check" node.
ON CAMERA: To prevent trolling, every trap passes through an automated physics and fairness filter. The scenario must be physically plausible, and the AI must have had a fair chance to avoid it. Spawning a wall in front of a moving car scores zero. Finding a brand-new, realistic blind spot earns a massive novelty multiplier.

[1:22] VISUAL: Highlight the final node: "Validated Edge-Case Dataset".
ON CAMERA: The output is a continuously growing dataset of verified failure modes. Think of it as a bug bounty for physical AI—instead of paying hackers to find software vulnerabilities, robotics companies crowdsource gamers to expose behavioral blind spots before deployment.

[1:38] VISUAL: Smash cut to gameplay UI. Caption: "Proof of Concept: Autonomous Driving"
VO: Here is how it works on the road.

[1:42] VISUAL: Screen recording: Nighttime street scene, hazard palette, budget meter.
VO: You play as the Hazard Director. Using a limited budget, you place everyday obstacles—a parked delivery van blocking sightlines, a cyclist, a pedestrian, a car braking hard.

[1:53] VISUAL: Screen recording: Player places a van and a pedestrian stepping out from behind it. The AI car approaches and crashes. Freeze-frame: "EDGE CASE FOUND +150".
VO: A parked van on the left. A pedestrian stepping out from behind it. The AI never sees it coming. A real, unscripted failure—discovered in seconds.

[2:05] VISUAL: Screen recording: Player spawns a pedestrian directly on the car's bumper. Red flash: "REJECTED: Unavoidable".
VO: Drop a hazard directly in front of the bumper, and the engine rejects it. If a human couldn't stop in time, it doesn't count.

[2:13] VISUAL: Screen recording: Analytics dashboard categorizing failures, then exporting an OpenSCENARIO file directly into esmini for replay.
VO: Every valid failure is automatically categorized, rewarded for novelty, and exported in OpenSCENARIO—the industry standard—so engineering teams can immediately replay and patch the failure in their own simulators.

[2:28] VISUAL: Team on camera. Split-screen icons: Car, sidewalk bot, drone, robotic arm.
ON CAMERA: Autonomous vehicles are just level one. Swap the environment and the physics engine, and this same framework stress-tests sidewalk delivery bots, drones in crosswinds, and warehouse arms. Wherever AI meets the physical world, the crowd can find its blind spots first.

[2:42] VISUAL: Return to the dark road footage. Slow fade to logo and team name.
VO: Somewhere tonight, a robot will encounter a situation nobody planned for. We’re making sure it has already seen it—because someone playing a game put it there.
```
