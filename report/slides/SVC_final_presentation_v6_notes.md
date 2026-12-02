# SVC final presentation v6: speaker notes

One section per slide, in order. The same notes are in the deck's notes pane.

## Slide 1: Title

Good morning. My project is about giving robots a sense of touch without adding any sensor. Every electric motor draws a current that is proportional to the force it produces. So when the robot touches something, the current already changes: the robot already 'feels' the contact, we just don't read it. SVC turns that current into a contact estimate: is something touching, where on the robot, how hard, and how sure we are. Then I test whether robot-learning methods can use it instead of expensive force and touch sensors. These are the three robots I used: a ViperX arm with a gripper, a four-fingered LEAP hand, and the Franka Panda in the LIBERO benchmark. Everything I show is in simulation, in the MuJoCo physics engine, with a deliberately realistic motor model.

## Slide 2: Motor current can stand in for force and touch sensors

Here is the whole talk in one slide. The claim: motor current can replace force and touch sensors for learning robots. Three numbers back it. Zero added sensors: we only use the current every servo already reports. In imitation learning, drawing the felt contact into the camera image raises success from 0.719 to 0.914 over ten tasks, which matches a perfect contact sensor. In reinforcement learning, SVC is the only current-based input that learns both force tasks, weight sorting and peg insertion, on every training run. The talk follows the arrow at the bottom: the problem, why it matters, what others did, my approach, what did not work, the final architecture, results, how realistic it is, and the limits.

## Slide 3: Problem statement (section)

Section one: the problem.

## Slide 4: Contact decides the task, but it is hidden and costly to sense

Most of manipulation is decided at the moment of contact: did I grasp it, how heavy is it, is the peg jammed. Three facts make this hard. First, contact is hidden: it happens under a fingertip or behind the object, so a camera barely sees it, and a camera can never see weight. Second, sensing it is expensive: wrist force sensors and touch skins cost a lot, break, and need wiring, so cheap robots don't have them. Third, and this is the opportunity: every motor already reports its current, and current is proportional to torque. So my question is: can motor current act as the robot's sense of touch, and can learning robots use it in place of real sensors?

## Slide 5: A push on the robot shows up in its motor current

The key idea, as a chain. Something pushes on the robot with a force F. Through the robot's geometry, the Jacobian J, every joint feels a torque, J-transpose F. Each motor is told to hold its position, so it pushes back, and to produce that torque it draws more current: current is torque divided by the torque constant k-t. And the servo already reports that current, every 4 milliseconds, in steps of 2.69 milliamps. The catch is in the bottom row. The current also contains the effort to hold the arm up against gravity, to accelerate it, to overcome joint friction, plus noise and offsets. The contact is a small part of that. So raw current cannot tell a light touch from a fast swing or a sticky joint. The whole estimator is about peeling away everything that is not contact, using a physics model of the robot.

## Slide 6: Why this? (section)

Section two: why this matters, shown with our own results.

## Slide 7: Without touch, the robot cannot tell what it is holding

Here is the clearest example. The robot must sort objects that look identical into two trays by their weight. On the left, the robot has only the camera and its joint angles. It picks the object up fine, but it cannot know the weight, so it chooses the right tray only 0.56 of the time: a coin flip. On the right, the same robot with SVC: from the motor current alone it feels how heavy the object is, and chooses the right tray 0.97 of the time. No camera trick can solve this task. It needs force.

## Slide 8: Wherever force matters, feeling it changes the outcome

Weight sorting is the most obvious example, but it is not the only one. Here are six results from this project where feeling force changes the outcome. One: weight sorting, from a coin flip to almost always the right tray. Two: inserting a peg into a tight hole. Without touch the policy jams the peg in about half of the episodes; with SVC it inserts it on every training run. Three: weighing what the robot holds, with no scale: a 500 gram steel weight is read within 17 to 38 grams, from current alone. Four: a four-fingered hand grasped and placed 40 of 40 objects, deciding grip and release from current. Five: learning from demonstrations on ten benchmark tasks: success goes from 0.72 to 0.91 when the felt contact is drawn into the camera image. Six: real force sensors drift. A policy trained with a real wrist sensor whose zero drifts by 1 newton falls to 0.73 right-tray rate; SVC stays at 0.99. I will come back to each of these in the results.

## Slide 9: Why read touch from motor current instead of adding a sensor

Why current, instead of just adding a sensor? Three reasons. One: it costs nothing. The servos used in low-cost robots, like Dynamixels, already report current over their data bus. Two: one signal gives three uses, which I show later: an overlay on the camera image for imitation learning, a software force sensor that can weigh things, and an input for reinforcement learning. Three: the same method works on three very different robots, a gripper, a four-fingered hand and an industrial arm; only one detection threshold changes per robot. So this gives touch to robots that cannot afford a force sensor, and a drift-free backup to those that have one.

## Slide 10: What others have done (section)

Section three: related work.

## Slide 11: Ways to give a robot a sense of touch

How have others given robots touch? The usual answer is to add a sensor: a wrist force/torque sensor, which only gives the total force at the wrist and drifts, or touch skin, as in Visible Touch, which needs the sensor both in training and in use. Industrial robotics has collision observers from Haddadin and De Luca, but they rely on precise drives or torque sensors and only say which link was hit. Manuelli and Tedrake's contact particle filter does locate contact with a confidence, but needs joint torque sensors. The closest work is Current as Touch by Ma and colleagues: no extra hardware, but they feed raw current into a learned policy, which is tied to one hand and one task. SVC sits in the last row: no hardware, and it explicitly says where, how hard and how sure, which any policy can then use. Its limitation is that it is simulation only so far. Current as Touch is also one of my baselines, so we compare against it directly.

## Slide 12: How I tackled this problem (section)

Section four: my approach.

## Slide 13: Four steps

The approach has four steps. Step one: simulate the motor honestly. MuJoCo gives the physics, and on top I model what a real Dynamixel would report: current in 2.69 milliamp steps, noise, a torque constant that is off, and friction. Step two, the core: estimate contact with physics, not with a neural network. Current becomes the outside torque on each joint, and that becomes a location and a force on the robot's surface, with a confidence. Step three: use the estimate in three ways. Step four: compare fairly. Every touch input is tested on the same robot, the same task and the same test episodes, against no force, raw current, the Current as Touch method, and a perfect sensor.

## Slide 14: Five questions, five physics blocks

The estimator answers five questions in a row, and each block exists because the version without it failed. First, how much outside push is on each joint? Current mixes contact with the effort of moving the arm, so a momentum observer subtracts the robot's own dynamics, and it does so without differentiating velocity to get acceleration, which would be very noisy. Second, is it only friction? Joint friction is large and changes, so it is learned online, but only while nothing is touching, so the contact itself is never learned away. Third, which push, and where? Torque tells how hard, not where. A contact can only push, never pull, and must lie inside a friction cone. Fitting that at every surface point rules out most places. Fourth, where exactly and how sure? One reading is ambiguous, so hundreds of candidate points slide over the surface and keep the ones that explain the data over time. Fifth, is it real? A single detection threshold gave false alarms on one robot and misses on another, so each robot has its own. Optionally a camera can help, but under one rule: it can confirm a contact the current nearly supports, never create one. That cut the location error by 35 to 43 percent.

## Slide 15: The equations behind each block

For those who want the maths, here are the equations behind each block. The momentum observer: r is K times the change in momentum minus the integral of the known torques and r itself. Differentiating shows that r follows the true outside torque as a first-order filter, r-dot equals K times tau-ext minus r. With K equal to 40 per second, that is a 25 millisecond lag. Friction: Coulomb plus viscous friction per joint, fitted online with recursive least squares, only during contact-free motion. The cone fit: for each candidate surface point x, find the non-negative combination of the six cone edges whose joint torques best match r. The leftover error e(x) says how well a push at x explains the data. The particle filter weights 300 candidate points by exp of minus e over 2 sigma squared, where sigma is the calibrated noise. Detection compares the best contact explanation against 'no contact'; the gap goes through a Hill curve with a robot-specific threshold. There is no neural network in the estimator: the only learned numbers are the friction coefficients, fitted online.

## Slide 16: From motor current to a contact the policy can see

This figure shows the whole idea on one real episode. Top row: the pipeline. Bottom left: the raw elbow current, the only input; you cannot see the contact in it by eye. Middle: the estimated outside torque, in blue, follows the true one, in grey, closely, even though the estimator never sees the truth. Right: the estimate is drawn into the camera image as a green marker and arrow, so an ordinary image-based policy can 'see' the touch.

## Slide 17: What didn't work (section)

Section five: what didn't work. These dead ends explain why the final design looks the way it does.

## Slide 18: Dead ends in the estimator

First, the dead ends on the sensing side. A learned contact model overfit, and a learned guard on the force channel doubled the weighing error, so the estimator stayed pure physics. Letting the camera decide contact on its own invented contacts, which is where the 'confirm, never create' rule came from. One detection threshold for every robot gave false alarms on one and misses on another, so each robot got its own. I also tried several refinements to the estimator: a friction gate, freezing the candidate points during contact, and learning the current offset online. They scored the same, 0.811 against 0.811 on the palm, or gained only 0.02 under offset, so I kept the simpler estimator. And choosing special probing poses to sharpen the location was only 0 to 16 percent better than random, so I dropped it.

## Slide 19: Dead ends in how the robot learns

Now the learning side. Drawing the full uncertainty cloud into the image confused the imitation policy: 0.819 against 0.914 for a single marker, so the overlay is a single point and arrow. Reinforcement learning that steers every joint from zero learned nothing on 0 of 15 runs. So, following standard residual reinforcement learning, the policy learns the contact decisions, how hard to grip, when to release, which tray, how to correct an insertion, on top of a base motion. Some hand tasks, weight sorting with the hand and wiping, were too hard for reinforcement learning with any input, even a perfect sensor, so they cannot tell sensors apart. A first peg task turned out to be solvable without force, so I built a tighter one where force matters. And plain grasping is not a good test of touch: with no touch the success, 0.55, ties every sensor. Touch only helps when the outcome depends on force, so the tests focus on those tasks.

## Slide 20: My architecture (section)

Section six: the final architecture.

## Slide 21: Current in, contact out, used three ways

This is the final system. On the left, the simulated robot: MuJoCo physics every 2 milliseconds, and the motor model, which turns the motor torque into current: torque divided by the torque constant, plus offset and noise, rounded to the real register steps. The estimator never sees the true force. Then the estimator, which runs every 4 milliseconds and is all physics: momentum observer, online friction learning, friction-cone fit, then the particle filter and detection. The output, in black, is the contact estimate: the chance of contact, where, how hard, the held object's mass, and how uncertain we are. It feeds three uses: an overlay on the camera image for imitation learning; a software force sensor that weighs objects and decides when to release; and an 11-number touch summary for reinforcement learning: the wrist force and torque, grip force, held mass, contact onset, chance of contact and force uncertainty. The policy acts every 40 milliseconds through inverse kinematics. The true force is only used to score the results and for the perfect-sensor baseline.

## Slide 22: Inside the estimator, on one episode

Here is the estimator on one episode, top to bottom. (a) The motor current as the servo reports it, rounded and noisy. (b) The estimated outside torque, thin line, against the truth, thick line. (c) The chance of contact for each jaw and the palm; the grey bands show when contact really happened. (d) How far the estimated contact point is from the true one. Timing: every 4 milliseconds the estimator reads current, updates torque, fits the cone and moves 300 candidate points; every 40 milliseconds the policy acts.

## Slide 23: Results (section)

Section seven: results, answering three questions: does current sense contact, does it help robots learn, and how does it compare with real sensors.

## Slide 24: Every touch input gets exactly the same test

Before the numbers, how we compare. For each task, the robot, controller, reward and test episodes are fixed; only the touch input changes. There are five inputs: no force at all, just camera and joint angles; raw current as numbers; Current as Touch, the published method; SVC; and a perfect force-and-touch sensor, simulated, which is the best case and not something a real robot has. Each is trained 3 to 5 times with different random seeds, and every trained policy is tested on the same 150 unseen episodes. Then a rank test across runs. A detail worth knowing: with 5 runs each, p = 0.004 means every SVC run beat every run of the competitor; with only 3 runs each, the smallest p possible is 0.05.

## Slide 25: Current alone detects and locates contact

First question: can current alone sense contact? These are detection scores per robot part, on test episodes never used for tuning. The LEAP hand's fingers score 0.94 to 0.96, the Panda's fingers 0.91 to 0.94, and the ViperX palm 0.76. The weak spots are the ViperX jaws, 0.62 to 0.69, and the Panda's hand body, 0.35: these are thin or rarely touched parts, so a touch there barely changes the current. False alarms stay at or below 2.6 percent on every robot. The contact location on the ViperX is found within 19 to 28 millimetres, and 13 millimetres when the camera confirms it.

## Slide 26: Weighing a held object with motor current alone

The first use: a software force sensor. Here the ViperX lifts a 500 gram steel weight, and the weight and grip force are computed only from motor current. The weighing error is 17 to 38 grams, the grip force is within 0.06 newtons, and while holding, jaw contact detection scores 0.98 to 0.995.

## Slide 27: Drawing the felt contact into the image raises success

Second question: does it help a robot learn? First, imitation learning on the LIBERO benchmark: ten pick-and-place tasks with a Franka Panda, five training runs each. With the camera image only, the policy succeeds 0.719 of the time. Drawing SVC's contact estimate into the image raises that to 0.914, with p = 0.004: every SVC run is above every camera-only run. Drawing perfect contact on all robot parts gives 0.804, and on the fingers only 0.898. So SVC equals perfect contact drawn on the same parts: 0.914 against 0.898 is not a significant difference, p = 0.69. To be precise: it matches perfect contact; it does not beat it. The video shows the three overlays side by side.

## Slide 28: The gain holds on a second, different policy network

Is the benefit tied to one network? I trained a second, quite different imitation network, ViLT, on the same data and conditions. On ViLT, camera only averages 0.59, SVC 0.82, and perfect contact 0.95. So SVC helps both networks by about 0.2. Two honest caveats. One camera-only ViLT run scored unusually high, 0.84, so with three runs the difference is not yet significant. And on ViLT, unlike the first network, perfect contact stays ahead of SVC. One perfect-contact run is still training, so that bar is the mean of the finished runs.

## Slide 29: Weight sorting: SVC is the only realistic input that learns it

Next, reinforcement learning, on weight sorting with the ViperX: 5 training runs, 150 test episodes each. Black bars: the share of all episodes where the object ended on the right tray. Grey bars: of the objects put down, how many were on the right tray. SVC reaches 0.40 placed and 0.97 right tray. No force, raw current and Current as Touch stay around 0.1 placed and near a coin flip on the tray. The perfect force-and-touch sensor gets 0.09 and 0.39: for reinforcement learning, raw force readings are harder to learn from than SVC's estimate of the held mass. Every SVC run beats every run of every other input, p = 0.004, and SVC ties the ceiling that is handed the true force and mass. The caveat: this is one task on one robot, which is why the next results add a second task. The video shows what the SVC policy feels: its force estimate against the true force, dashed.

## Slide 30: With few demonstrations, SVC beats a real F/T sensor

How does SVC compare with a real force sensor? Imitation learning on weight sorting, against the number of demonstrations. With only 25 demonstrations SVC picks the right tray 0.96 of the time against 0.71 for the real force-and-touch sensor, p = 0.05 with 3 runs each, the smallest possible. With 400 demonstrations both reach 0.99. No force stays between 0.46 and 0.72. If the real sensor's zero drifts by 1 newton after taring, as real wrist sensors do, it falls to 0.73 while SVC stays at 0.99. With clean data and many demonstrations it is a tie, 0.41 against 0.42 placed. So SVC wins when data is scarce or the sensor drifts, and ties otherwise.

## Slide 31: Peg insertion: only SVC succeeds on every run

One task is weak evidence, so here is a second task where force matters: inserting a peg into a tight hole. The bars are the share of episodes where the peg goes in, one bar per training run. SVC is at 0.97 to 0.98 on all three runs. The perfect sensor reaches 0.99 on two runs but fails completely on the third. Current as Touch and raw current each work on one run only. Without force the policy jams the peg in about half of the episodes. Reinforcement learning is known to vary a lot between runs; the point here is that SVC is the input that makes it reliable. Some runs are still finishing their final test, as noted on the slide; their bars show the latest training score.

## Slide 32: What the results show, and what they do not

To be clear about what these results mean, here is the scorecard. Shown: current alone detects contact and weighs held objects. In imitation it raises success from 0.72 to 0.91, equal to perfect contact on the same parts, and it helps a second network too. In reinforcement learning it is the only input that learns weight sorting and peg insertion on every run. And it beats a real force sensor when demonstrations are few or the sensor drifts. Not shown: SVC does not beat perfect contact, it matches it, and on the second network perfect contact is ahead. With plenty of clean data, it ties a real force sensor. The reinforcement-learning claim rests on two tasks on one robot. And there is no hardware result yet. So the claim I defend is: current-based contact estimation can stand in for force and touch sensing on force-dependent tasks.

## Slide 33: Realism: proof it actually works (section)

Section eight: realism. With no hardware, the most important question is whether this would survive a real motor. My answer is to simulate every error a real servo makes, and push them past real levels.

## Slide 34: What the simulated motor gets wrong on purpose

On the left are errors that are always on, in every result you have seen: current rounded to the real 2.69 milliamp register steps, 5 milliamp noise whose level changes per episode, a torque constant that is off by up to 10 percent, and friction, damping and mass all randomised. The estimator uses the nominal model, so it never knows the truth. On the right are stress tests, switched on one at a time and then all together: lag and stale reads, a current offset that wanders, the torque constant drifting with heat, encoder offset, friction that grows with load, gear backlash, the servo's own PID controller oscillating, and gearbox friction rising as it warms up.

## Slide 35: Which motor errors hurt the contact estimate

Here each motor error is switched on alone, and we measure how much the palm detection score drops, in points out of 100, on 60 ViperX test episodes. Grey bars are harmless: lag, stale reads, torque-constant drift, encoder offset, gear backlash and gearbox warm-up each cost less than 2 points. The servo's own PID oscillating costs about 5 points. Two errors are clearly harmful: a constant current offset of 5 milliamps, about 10 points, and friction that grows with load, about 11. With everything at once, palm detection drops from 0.79 to 0.54 and false alarms rise to about 15 percent. That stack is deliberately beyond what a real servo does. So the current offset is the error to worry about; I come back to it in the limitations.

## Slide 36: Trained policies under motor errors they never saw

Now the trained policies themselves, tested under motor errors they never saw in training. Weight sorting, 5 runs, 150 episodes each. SVC places 0.40 with no error, and the same under backlash and PID oscillation. A 20 milliamp current offset drops it to 0.29, about a quarter fewer successes; with everything on it is 0.35. Current as Touch and raw current start around 0.1 and stay low, so SVC stays well ahead in every condition. In imitation with all errors on, SVC still picks the right tray 0.93 to 0.98 of the time, against 0.76 for raw current and 0.69 for Current as Touch. For peg insertion, the Current as Touch policy collapses from 0.97 to 0.06 when all errors are on. The SVC peg policies are tested once their training finishes.

## Slide 37: The same estimator on a four-fingered hand

The same estimator, with only its detection threshold changed, works on a very different robot: a four-fingered LEAP hand on a UR5e arm. Contact detection per finger scores 0.94 to 0.96, the hand grasped and placed 40 of 40 objects with grip and release decided from current, and the weighing error is 20 to 70 grams. One caveat: the force on each individual finger is not accurate, so I don't claim per-finger force.

## Slide 38: Limitations (section)

Section nine: limitations, and how each can be overcome.

## Slide 39: What is not shown yet, and the way forward

The biggest limitation: there is no hardware, every number is simulated. The way forward is to run the same probing motions on a real ViperX, fit its motor model, and compare. Second, a current offset is the weak spot. Learning it online helped only slightly, plus 0.01, so the next idea is to calibrate at rest and add a temperature model. Third, in reinforcement learning the policy learns the contact decisions on top of a base motion; learning the whole motion end to end, starting from easy start states, is training now. Fourth, the RL claim rests on two tasks on one robot. Fifth, on the second imitation network the gain is not yet significant and needs more runs. Sixth, force on each finger of the hand is inaccurate, which needs per-finger calibration. And LIBERO's Panda has industrial motors, not hobby servos, so it should be re-rendered with the hobby-servo model.

## Slide 40: References

These are the main references: MuJoCo for the physics; Haddadin and De Luca, Manuelli and Tedrake, and Liang and Kroemer for contact sensing without force sensors; Current as Touch as the closest prior work; LIBERO, ViLT, LEAP Hand and ALOHA for the benchmarks, networks and hardware designs; and PPO, Stable-Baselines3 and residual reinforcement learning for the learning side.

## Slide 41: Thank you

To sum up in three points. One: motor current alone can detect, locate and weigh contact, with no added sensor. Two: drawn into the camera image it raises imitation success from 0.72 to 0.91, matching perfect contact. Three: in reinforcement learning it is the only current-based input that learns weight sorting and peg insertion on every run. The caveat is that this is all simulation; the next step is a real ViperX. Thank you, I'm happy to take questions.
