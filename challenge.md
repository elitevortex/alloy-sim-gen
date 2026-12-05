# Build the missing piece of the physical AI stack

**Alloy Robotics | OpenAI Physical AI Hackathon, Saturday 5 December 2026**

Co-hosted by Alloy Robotics and OpenAI. Gold sponsors: Cloudflare and Antioch. Ecosystem partner: Stone & Chalk.

> Converted from the official challenge brief PDF for repo context.

## The brief

Build one working tool for physical AI, or for the robotics stack beneath it, by **6:30pm today**. You do not need a robot or any robotics experience to win.

### The spirit of the hackathon

- The prompt is open-ended on purpose. Novel, left-of-field ideas are welcome and won't be penalised.
- Follow what excites you, not what you think will score highest. Don't over-index on fitting the criteria.
- Build something real, useful, and technically impressive or interesting. Nonsense with nothing working underneath misses the mark, and so does playing it safe.
- "We can't be excited about your project if you yourself are not excited."

### The challenge

- **Robotics:** engineering physical machines. Covers hardware, control loops, middleware, simulation, safety and fleet operations.
- **Physical AI:** AI that perceives, reasons and acts in the real world (robots, drones, smart sensors, human-in-the-loop systems). It learns from real and simulated experience instead of running fixed scripts.

> **Pick one real bottleneck in building, training, testing or running physical AI, and ship a working tool that fixes it.**

Physical AI runs on top of the robotics stack, and that stack is missing most of the software and workflow tooling modern AI teams expect. Build for the people who make and operate these systems, not a one-off robot trick. Examples:

- **Debugging and eval:** a tool that reads robot run logs and video, finds where a policy failed, and proposes the next experiment (see Fastloop below).
- **Data and simulation:** a pipeline that turns phone video into training demonstrations, filters bad episodes, or scores whether a simulated run will transfer to real hardware.
- **Control, safety and ops:** a teleoperation interface that maps one person's movement onto different robot arms, a guardrail that catches unsafe actions before they run, or a fleet monitor for 50 machines at once.

People from adjacent fields (software, games, VFX, audio, DevOps, finance, medicine) often spot bottlenecks that robotics insiders have stopped noticing.

## What is the robotics stack?

The stack is a tree: Umbrella → Domain → Discipline → Specialism.

- **Hardware**
  - Mechanisms: Kinematics, Dynamics, Mechanism design
  - Actuation: Electric drives, Hydraulics and pneumatics, Soft actuation
  - Sensing: Vision and range, Proprioception, Touch and force
  - Electronics: Power systems, Embedded computing, Communication buses
- **Intelligence**
  - Perception: Computer vision, State estimation, Localisation and mapping
  - Planning: Task planning, Motion planning, Navigation
  - Control: Feedback control, Optimal control, Force control
  - Learning: Imitation learning, Reinforcement learning, Robot foundation models
- **Infrastructure**
  - Robot software: Middleware, Real-time systems, Firmware
  - Simulation: Physics simulation, Digital twins, Synthetic data
  - Data: Logging, Datasets, Evaluation
  - Fleet operations: Monitoring, Over-the-air updates, Maintenance
- **Human factors**
  - Safety: Functional safety, Standards and certification
  - Human-robot interaction: Teleoperation, Collaboration, Interfaces
  - Security: Cybersecurity, Physical security

## Why is it so fragmented?

Web and cloud software run on uniform servers and shared standards. Robots don't. Every robot has different joints, sensors, compute and physics. Hardware, firmware, ML and operations teams each use separate tools under conflicting constraints, from millisecond motor loops to cloud training. Simulation never matches real friction, contact, lighting or delay.

Open datasets, models, cloud GPUs and simulators exist, but most of the tooling a software team expects around them doesn't. Teams glue the pieces together and build the rest in-house. Every seam between those branches is a gap, and those gaps are where you build.

## Picking a problem

Start anywhere in the stack. A personal or unusual problem counts as much as an industry one, as long as it's real and technically interesting. There's no declaration of problem area and no check-in, but you should probably pitch your idea to mentors and judges before building it.

### Six questions to spark ideas (optional, no extra credit)

1. How does every run make the next run better, without a person reading logs?
2. Where do the next billion hours of robot training data come from, and who gets paid?
3. If a humanoid is a worker rented by the hour, what lets software direct a person the way it would direct a humanoid?
4. How does one person's movement drive many different bodies?
5. What stops a robot being hijacked, or doing what it should not?
6. What breaks at robot 100 that did not break at robot 1?

## What we want to see

- **Build what excites you.** Judges can tell a team having fun from a team chasing a score.
- **Novel beats safe.** A strange idea that works a little beats a polished version of the obvious thing.
- **One finished thing beats five half-built ones.** A tight, considered build that actually works at 6:30pm shows sharp judgement.
- **Real substance over empty gimmicks.** Put genuine technical craft underneath it.

## Submission (by 6:30pm, hard cutoff)

Everything you submit, including the repo, must be started on the day. **Every builder** fills out [tally.so/r/VpJGLa](https://tally.so/r/VpJGLa). **One person per team** submits the video, repo and optional slides.

Form fields:

1. **About you (everyone):** full name, email, team name, role on the team, "Are you submitting your team's video?" (Yes / No).
2. **If Yes (one per team):** team size (optional), "What you built, in one sentence", repo link, **3-minute video link (unlisted YouTube only)**, and an optional backup slides link (live Google Slides, Canva, Pitch or Figma).
3. **If No:** "Who on your team is submitting the video?"
4. **OpenAI reflection (everyone):** paste the form's prompt into Codex and paste its reply, or write it yourself.
5. **Feedback (everyone):** event feedback, plus an optional opt-in for the next hackathon.

Submissions are final (no resubmissions). There's a final reminder at 6:00pm. If Tally is down, post in `#builders-only` on Discord.

**Finalist pitches:** the top 10 are announced on the mic (not on Discord) at 7:15pm. Pitches run 7:25 to 8:25pm (hard stop 8:40pm): a 3-minute pitch plus 2 minutes of Q&A. A live demo is strongly preferred over a deck, so keep the backup slides updated in case your laptop won't connect.

## How it is judged

Judges walk the floor all day (informal, so show work in progress). After 6:30pm, judges watch the 3-minute videos and pick the top 10. The video round is scored on **Fun**, **Problem worth solving** and **Degree of difficulty**. Scores reset for the live pitch, where all four criteria below apply, each out of 10 with equal weight (total out of 40). Hardware, simulation and pure software are scored the same way.

| Criterion | The question | 2 | 5 | 8 |
|---|---|---|---|---|
| **Fun** | Do you want a go when they show it? | Dutiful; nobody in the room leans in. | The team clearly enjoyed it. | The room laughs or gasps, and judges ask to try it themselves. |
| **Problem worth solving** | Is it a real problem in robotics that robotics people have missed or left unsolved? | A well-served problem, solved again. | A real gap, already known to insiders. | A gap only their outside field could see; insiders say "huh, true". |
| **Live demo** (live pitch only) | How much of it can they show running live, start to end? | Slides and "imagine if". | Works with a hiccup, or shown from a recording. | Live, first try, end to end. |
| **Degree of difficulty** | How hard was what they pulled off in 9 hours? | Could be done in an hour. | A solid day's work. | You wouldn't have believed it could be done in a day. |

The anchors are sized to what a team can honestly build in one day. A 5 is a solid hackathon project.

## Prizes

Over A$100,000 in credits across the top three teams (per team, split across members):

| Place | Prize |
|---|---|
| 1st | A$91,000+: A$70,000+ Cloudflare credits + A$21,000+ OpenAI credits |
| 2nd | A$14,000+ OpenAI API credits |
| 3rd | A$7,000+ OpenAI API credits |
| People's Choice | Surprise prize (audience QR vote) |
| Best Use of Alloy | Certificate + A$1,000 Alloy credits + technical feedback session with Alloy Robotics' Head of Engineering + a social post |
| Best Use of Antioch | Certificate + 100 GPU hours + technical feedback session with Antioch's CTO + social coverage (reviewed and announced after the event) |

Every builder who shows up gets US$200 in OpenAI API credits plus 1 month of ChatGPT Pro (US$200 plan), emailed at kickoff. There is no MVP award.

**Judges:** Hugh Phan (Alloy Robotics), Julia Chen (Alloy Robotics), Freesia Gaul (On Zero), Dre Turnbull (OpenAI), Mike Snowden (Cloudflare), David van Vliet (Antioch).

## What you have to build with

Power at every seat; Wi-Fi provided (credentials at kickoff). **Any AI tools are fine, but list the ones you used in your README.**

### Alloy

Logging or comparing robot runs? Put your data in Alloy. Sign up at [aus.usealloy.ai/sign-up](https://aus.usealloy.ai/sign-up) to store, inspect and compare runs in one place. Using it makes you eligible for Best Use of Alloy.

### OpenAI and Cloudflare

- US$200 in OpenAI API credits + 1 month of ChatGPT Pro per builder. Warning: if you're already on a higher-tier ChatGPT plan, redeeming Pro downgrades it, so use a separate account.
- First-place Cloudflare credits go toward Cloudflare's developer platform: Workers (apps/APIs), Workers AI (model inference) and R2 (storage).

### Antioch (hosted cloud simulation)

Hosted cloud simulation for realistic robots, with no local GPU or Isaac install needed.

- Covered under Alloy Robotics' org (`org_HnzN6KJUhcYpReO2`) for **4 to 6 Dec only**. Access expires after Sun 6 Dec, so **export outputs by Sunday night**: `uv run antioch scenario download RUN_ID`.
- Alex Langshur (CTO) gives a live Zoom intro at 10:30am, then Discord office hours 10:35 to 10:55am. David and Mason are in `#antioch` all day.
- **Compute and onboarding:** 32 RTX Pro GPUs reserved (about one GPU per person); ask the organisers if you hit limits or want more. Accept your email invite first (console.antioch.com) and install the SDK (concurrency is 0 until Saturday). There are 22 pre-loaded org assets plus stock Isaac 6.0.1 assets.
- **Starter repo and workflow:** `antioch-robotics/alloy-hackathon` with an SO-101 twin, example sims and teleop. SDK 0.5.748 / Isaac Sim 6.0.1 (Python 3.12, `uv sync --locked`). Prefer async jobs (`--no-stream`, given US/UK latency). Run `uv run antioch setup` for the Antioch agent (Isaac 6+ API and URDF-to-USD).
- **Best Use of Antioch looks for:**
  - A full sense-think-act loop in sim (not just waypoint following)
  - Training or evaluating policies in Antioch
  - Sim-to-real transfer on physical hardware (optional bonus, not required)

### Open resources (optional)

All links are in `#resources` on the Alloy Robotics Discord.

- **Open datasets:** Open X-Embodiment and Hugging Face LeRobot datasets.
- **Simulators and models:** MuJoCo, PyBullet, LeRobot, SmolVLA, ROS 2 docs.
- **Roadmap and reading list:** the Physical AI roadmap ([usealloy.ai/roadmap](https://usealloy.ai/roadmap)) plus a short video and reading list.
- **Bring your own setup:** your own hardware, webcam, phone, synthetic data or stack. No robot required.

### Help and Discord

Mentors walk the floor. Discord: [discord.gg/Z4qChucxEp](https://discord.gg/Z4qChucxEp). Channels: `#antioch` (support), `#team-submissions`, `#ask-the-mentors`, `#resources`, `#find-a-team`, `#showcase`, `#builders-only`.

## The day

Doors open 9:00am (check in for a role sticker). Registration closes 9:45am. Tea and coffee 10:00am to 5:00pm. Dinner at 6:15pm (builders only). Spectators (recruiters, founders, investors) join from 6:45pm, and a live TV job board runs all day.

| Time | Event |
|---|---|
| 9:00am | Doors open, check-in |
| 9:45am | Registration closes |
| 10:00am | Welcome and kickoff |
| 10:30am | Build starts + Antioch intro (office hours 10:35 to 10:55) |
| 1:00pm | Lunch |
| 6:15pm | Dinner (builders) |
| 6:30pm | **Submissions close** (hard; 6pm reminder) |
| 6:45pm | Spectators admitted |
| 7:15pm | Top 10 announced on the mic |
| 7:25pm | Pitches until 8:25 (8:40 hard stop); QR vote 8:25 to 8:45 |
| 8:50pm | Winners announced (wrap 9:00pm) |

## FAQ

- **Teams:** 4 to 6 builders, submitted in `#team-submissions` by Fri 4 Dec, 11:59pm. No team assignment; if you don't have a team, arrive at 9:00am and find one before 9:45am.
- **Do I need a robot?** No. Use open datasets, a local simulator, Antioch cloud sim, your own camera or pure software.
- **Is hardware scored higher?** No. Everything is scored on the same 40-point sheet.
- **AI tools?** Yes, any. List them in the README.
- **Switch problem area mid-day?** Yes. Nobody checks.
- **Can we mock parts?** Yes, as long as the core loop runs live and mocked parts are **labelled as mocked in the product and the README**. Live demo only scores what visibly runs on stage, so mocked parts earn no credit on their own.

## Worked example: Fastloop

Built by Hugh's team in one day at an SF physical AI sprint (17 Aug 2026), where it won. Treat it as a bar for scope and honesty, not a template to copy.

**The pitch:** two gaps slow down robotics models: defining specific tasks beyond text alone, and evaluating whether a run actually worked. Solve both and you get a loop that improves itself.

1. **Set the task in 3D.** For an SO-101 arm and two cups, a model generated 3D motion from a prompt, refined in words ("make the arc higher").
2. **Run it.** SmolVLA (~450M params) ran ~50 rollouts per round in simulation on Antioch.
3. **It failed.** Lifting a cube hit 0% success, and fine-tuning on failures went nowhere.
4. **Close the loop.** A larger instructor model read the logged cube height, gripper opening and joint state, broke the task into sub-goals, and rewrote the prompt. After LoRA fine-tuning (~9 samples), a run succeeded, and they showed a missed grasp alongside it.

**Why Fastloop won:**

- **Named the gap:** framed the two bottlenecks up front.
- **Showed the whole loop:** setup, sim, logs, prompt rewrite and fine-tuning, end to end.
- **Showed the failures:** putting 0% and a missed grasp on screen kept it honest.
- **Built for speed:** SmolVLA kept LoRA updates fast enough for one day.
