# SVC final presentation v5: speaker notes

One section per slide, in order. The same notes are in the deck's notes pane.

## Slide 1: Feeling touch through motor current

Good morning. My project is about giving robots a sense of touch without adding any sensor. Every motor in a robot reports how much electric current it draws, and that current is proportional to the force the motor is producing. So when the robot touches something, the current already changes: the robot already 'feels' the contact, we just don't read it. SVC turns that current into a contact estimate: is something touching, where, how hard, and how sure we are. I then test whether robot-learning methods can use it instead of expensive force and touch sensors. The three robots on the slide are the ones I used: a ViperX arm with a gripper, a LEAP four-fingered hand, and the Franka Panda in the LIBERO benchmark. Important up front: everything I show is in simulation (MuJoCo). No real hardware was used.

## Slide 2: Words used in this talk

Before starting, a few words I will use a lot. 'Current' is the motor current; it is our only sensor. An F/T sensor is the expensive force/torque sensor at the wrist; a tactile sensor is touch skin on the fingers. Imitation learning means copying demonstrations; reinforcement learning means learning by trial and error with a reward. A seed is one independent training run. I report several seeds so that a result is not luck. F1 is a detection score between 0 and 1. The 'oracle' or perfect sensor is a simulated ideal force sensor; it is the best case, not something a real robot has. Current as Touch is the most similar published method, and residual control means the learned policy only corrects a scripted motion.

## Slide 3: Problem statement

Section one: the problem.

## Slide 4: Touch decides whether a grasp works, but cameras cannot see it

Most of manipulation is decided at the moment of contact: did I grasp it, how heavy is it, is the peg jammed. Three facts make this hard. First, contact is hidden: it happens under a fingertip or behind the object, so a camera barely sees it. Second, sensing it is expensive: wrist force sensors and touch skins cost a lot, break, and need wiring, so cheap robots simply don't have them. Third, and this is the opportunity: every motor already reports its current, and current is proportional to torque. So the information is already there. My question is in the black box: can motor current act as the robot's sense of touch, and can learned policies use it in place of real sensors?

## Slide 5: Why this?

Section two: why this matters.

## Slide 6: Without touch, the robot cannot tell what it is holding

Here is the task that shows why touch matters. The robot must sort objects that look identical into trays by their weight. On the left, the robot has only the camera and its joint angles: it picks the object up fine, but it cannot know the weight, so it often goes to the wrong tray. On the right, the same robot with SVC: from the motor current alone it feels how heavy the object is and chooses the correct tray. No camera trick can solve this task. It needs force.

## Slide 7: Three reasons this is worth doing

Three reasons. One: it costs nothing. The servos we use, Dynamixels, already report current over their data bus. Two: one signal gives three uses, which I show later: a picture overlay for imitation learning, a software force sensor that can weigh things, and an input for reinforcement learning. Three: real force sensors drift. If a wrist sensor's zero drifts by just 1 newton after taring, a policy trained on it drops from 0.99 to 0.73 correct-tray rate. SVC learns the motor's friction online and does not carry that offset.

## Slide 8: What others have done

Section three: related work.

## Slide 9: Ways to give a robot a sense of touch

How have others given robots touch? The usual answer is to add a sensor: a wrist force/torque sensor, which only gives the total force at the wrist and drifts, or touch skin, as in Visible Touch, which needs the sensor both in training and in use. Industrial robotics has collision observers from Haddadin and De Luca, but they rely on precise drives or torque sensors and only say which link was hit. Manuelli and Tedrake's contact particle filter does locate contact with a confidence, but needs joint torque sensors. The closest work is Current as Touch by Ma and colleagues: no extra hardware, but they feed raw current into a learned policy, which is tied to one hand and one task. SVC sits in the last row: no hardware, and it explicitly says where, how hard, and how sure, which any policy can then use. Its limitation is that it is simulation only so far.

## Slide 10: How I tackled this problem

Section four: my approach, and how it changed over the two months.

## Slide 11: Four steps

The approach has four steps. Step one: simulate the motor honestly. MuJoCo gives the physics, and on top I model what a real Dynamixel would report: current in 2.69 milliamp steps, noise, a torque constant that is off, and friction. Step two, the core: estimate contact with physics, not with a neural network. Current becomes the outside force on each joint, and that becomes a location and a force on the robot's surface, with a confidence. Step three: use the estimate in three ways. Step four: always compare on exactly the same episodes against no force, raw current, Current as Touch, and a perfect sensor, so the comparison is fair.

## Slide 12: Two months, from an idea to tested evidence

This is how the project actually progressed. I started on October 27 by building the simulators. By October 30 the estimator was tuned for each robot, and I ran a go/no-go test before investing in imitation learning: a perfect contact overlay gave 0.887 against 0.727 without it, so the idea was worth pursuing. The LIBERO imitation study then showed 0.72 to 0.91 with SVC. In early November I added camera fusion, which cut location error by 35 to 43 percent, ran the first servo-error tests, and got the LEAP hand placing 40 of 40 objects. Then came reinforcement learning on several tasks and robots; this is where I had to switch to residual control and add the Current as Touch baseline. Mid-November I audited everything: tried an improved estimator, re-tested 94 trained policies with one fixed protocol, and ran imitation tests A to G. The last week added seeds to reach statistical significance, a harder peg task, new servo-error tests, and the from-scratch curriculum.

## Slide 13: What changed along the way, and why: the estimator

The final estimator was built up step by step, and each block answers a failure. Raw current mixes the force from contact with the force needed just to move the arm, so I used a momentum observer, which gives the outside torque on each joint without needing acceleration. Then joint friction was hiding small contacts, so I added online friction learning. Torque tells how hard but not where, so I added the friction-cone fit and a particle filter, which give location, force and a confidence. A single detection threshold did not work on all robots, so each robot got its own: ViperX 16, LEAP 4, Panda 64. Finally, the camera: used naively it invented contacts, so the rule became 'tip, not create': vision may only confirm what the current already nearly supports. That cut location error by 35 to 43 percent.

## Slide 14: What changed along the way, and why: learning and testing

The learning side changed just as much. In imitation, drawing the full uncertainty cloud into the image hurt: 0.819, against 0.914 for a single point, so I kept the simple marker. In reinforcement learning, letting the policy control the arm freely learned nothing on 0 of 15 seeds, so I moved to residual control on a scripted plan. To make the claim fair I added strong baselines: Current as Touch, raw current, and a true-force sensor. I found the early tests were not comparable across runs, so I fixed one protocol of 150 test episodes and re-tested all 94 trained policies. With three seeds no test can reach significance, so weight sorting got five seeds, giving p = 0.004. The first peg task could be solved without force, so I built a harder version. And on November 20 my own first write-up over-claimed; since then I report with a blunt scorecard. For example: SVC matches perfect contact, it does not beat it.

## Slide 15: The estimator, version by version

The estimator itself went through three versions. Version 1 is the pipeline I just described, and it is what every result in this talk uses. Version 2, in mid-November, added a friction gate and froze the particles during contact. It scored the same as v1, for example palm F1 0.811 both, so I kept the simpler v1. Version 3, two days ago, targets the weakest point: a constant offset in the current sensor. It learns that offset when nothing is touching. Honestly, the gain is small: with a 20 milliamp bias the jaw detection score goes from 0.41 to 0.43, and the trained policy goes from 0.29 to 0.30 placed. So bias remains an open problem, and I list it under limitations.

## Slide 16: From motor current to contact a policy can see

This figure shows the whole idea on one episode. On the left is the raw elbow current, the only input. In the middle, the estimated outside torque follows the true one closely, even though the estimator never sees the truth. On the right, the estimate is drawn into the camera image as a marker and arrow, so an ordinary image-based policy can 'see' the touch.

## Slide 17: A software force sensor: weighing with current alone

One use is a software force sensor. Here the ViperX lifts a 500 gram steel weight, and the weight and grip force are computed only from motor current. The weighing error is 17 to 38 grams, grip force is within 0.06 newtons, and jaw contact detection scores 0.98 to 0.995.

## Slide 18: What didn't work

Section five: what didn't work. I'm keeping these on record on purpose.

## Slide 19: Failures, and what each one taught me

Here are the main failures and what each taught me. Free RL control never learned, 0 of 15 seeds, which is why I use residual control. RL completely from scratch, with no scripted reach, placed nothing after 30 million steps for any sensor, even the perfect one: reaching, not sensing, is the bottleneck. A curriculum is running now to fix that. On the hand force tasks, weight sorting with the hand and wiping, nothing learned, even with a perfect sensor, so the task was the problem. The uncertainty cloud overlay hurt imitation. A learned likelihood overfit, and a guarded force channel doubled the payload error, so the estimator stays pure physics. Choosing clever probing poses was only 0 to 16 percent better than random, so I dropped it. And peg insertion v1 turned out solvable without force, so I made v2.

## Slide 20: My architecture

Section six: the final architecture.

## Slide 21: Current in, contact out, used three ways

This is the final system. On the left, the simulator: MuJoCo physics at 2 millisecond steps, and the motor model, which turns the motor torque into current: torque divided by the torque constant, plus bias and noise, rounded to the real register steps. Then the estimator, which is all physics and no learning: momentum observer, online friction learning, friction-cone fit, and particle filter. The output, in black, is the contact estimate: the chance of contact, where, how hard, the held object's mass, and how uncertain we are. It feeds three uses: an image overlay for imitation learning, a software force sensor, and 11 numbers for reinforcement learning. There is no MPC and no learned dynamics model: the robot follows a fixed plan or a learned policy through inverse kinematics. Only the sensing changes between experiments, which keeps comparisons clean.

## Slide 22: Inside the estimator, on one episode

Here is the estimator working on one episode, top to bottom. (a) The motor current as the bus reports it, quantised and noisy. (b) The estimated outside torque, thin line, against the truth, thick line. (c) The chance of contact for each jaw and the palm; grey bands show when contact really happened. (d) How far the estimated contact point is from the true one. Timing: every 4 milliseconds the estimator reads current, updates torque, fits the cone and moves 300 particles; every 40 milliseconds the policy takes an action. (Earlier documents said 200 and 20 hertz; the real rates are 250 and 25 hertz, the same for every run, so comparisons are unaffected.)

## Slide 23: Results

Section seven: results, in three parts: estimation, imitation learning, and reinforcement learning.

## Slide 24: Current alone detects, locates and weighs contact

First, can current alone sense contact? On held-out test episodes, never used for tuning: on the LEAP hand the detection score is 0.94 to 0.96; on the ViperX gripper 0.62 to 0.76. False alarms stay at or below 2.6 percent on every robot. The contact location is found within 19 to 28 millimetres, and 13 millimetres when the camera helps. The weakest spot is the ViperX jaws: they are thin and light, so a touch there barely changes the current.

## Slide 25: Drawing the felt contact into the image raises success

Second, imitation learning on the LIBERO benchmark, 10 tasks, 5 seeds. With the plain camera image the policy succeeds 0.719 of the time. Drawing SVC's contact estimate into the image raises that to 0.914, with p = 0.004: every SVC seed is above every plain seed. Drawing perfect contact on all robot parts gives 0.804, and on the fingers only 0.898. So SVC matches perfect contact drawn on the same parts: 0.914 against 0.898 is not a significant difference (p = 0.69). I want to be clear: it matches, it does not beat perfect contact. The video shows the three overlays side by side.

## Slide 26: Weight sorting: only SVC learns it on every seed

Third, reinforcement learning on weight sorting with the ViperX, 5 seeds, 150 test episodes each. Black bars: the share of all episodes where the object ended on the correct tray. Grey bars: of the objects put down, how many were on the correct tray. SVC reaches 0.40 placed and 0.97 right tray. The real F/T + touch sensor gets 0.09 and 0.39: in RL the raw force reading is harder to learn from than SVC's mass estimate, although in imitation the same sensor ties SVC. Every SVC seed beats every seed of every baseline, p = 0.004, and SVC ties the privileged ceiling that is given the true force and mass. The caveat: this is one task on one robot. The video shows what the SVC policy sees, its force estimate, against the true force dashed.

## Slide 27: With few demonstrations, SVC beats a real F/T sensor

How does SVC compare with a real force sensor? In imitation learning on weight sorting, with only 25 demonstrations SVC picks the right tray 0.96 of the time against 0.71 for the real F/T + touch sensor (p = 0.05, 3 seeds). With 400 demonstrations both reach 0.99. No force at all stays between 0.46 and 0.72. If the real sensor's zero drifts by 1 newton after taring, it falls to 0.73 while SVC stays at 0.99. With clean data and many demonstrations it is a tie, 0.41 vs 0.42 placed. So SVC wins when data is scarce or the sensor drifts, and ties otherwise.

## Slide 28: Peg insertion v2: only SVC solves it on every seed

A single task is weak evidence, so I added a second one where force matters: peg insertion v2. The numbers are the share of episodes where the peg goes in. SVC is at about 0.95 or higher on all three seeds. The perfect sensor reaches 0.98 to 0.99 on two seeds but fails completely on the third. Current as Touch and raw current each work on one seed only. Without force the policy jams the peg in about 58 percent of episodes. The star means the run is still training and the value is the latest training number, not the final test.

## Slide 29: Realism: proof it actually works

Section eight: realism. Since there is no hardware, the most important question is whether this would survive a real motor. My answer is to simulate every error a real servo makes, and push them past real levels.

## Slide 30: What the simulated motor gets wrong on purpose

On the left are errors that are always on, in every result: current rounded to the real 2.69 milliamp register steps, 5 milliamp noise that changes per episode, a torque constant that is off by up to 10 percent, and friction, damping and mass all randomised. The estimator uses the nominal model, so it never knows the truth. On the right are stress tests I switch on one at a time: lag and stale reads, sensor bias that wanders, the torque constant drifting with heat, encoder offset, friction that grows with load, and the new Wave C: gear backlash, the motor's own PID oscillating, and gearbox friction rising as it warms up. The true force is used only to score results and for the perfect-sensor baseline; SVC never sees it.

## Slide 31: Which motor errors hurt the estimate (Wave A)

Wave A switches on one error at a time and measures the change in detection, false alarms and location error on 60 ViperX test episodes. Most errors are harmless: lag, stale reads, torque-constant drift and encoder offset barely move the numbers. Two are harmful: a constant current bias, and friction that grows with load. Together they push palm false alarms up to 11.9 percent. This is why bias became the focus of estimator v3.

## Slide 32: Gear backlash, PID oscillation and gearbox warm-up

Wave C, finished yesterday, adds three errors the earlier model left out. Same 60 ViperX test episodes. Gear backlash, at 10 or 30 milliseconds, changes nothing measurable. The motor's internal PID oscillating at 15 milliamps lowers the palm detection score from 0.79 to 0.74. Gearbox friction rising with temperature, even at 300 percent per minute, costs very little. Only when everything from Wave A and Wave C is stacked together does it hurt: palm detection drops to 0.54 and palm false alarms rise to 14.9 percent. That stack is deliberately beyond what a real servo does.

## Slide 33: Trained policies under motor errors they never saw

Now the trained policies themselves, tested under motor errors they never saw in training. Weight sorting, 5 seeds, 150 episodes each. SVC places 0.40 with no error, and stays the same under backlash and PID oscillation. A 20 milliamp bias drops it to 0.29, about a quarter fewer successes; with everything on it is 0.35. Current as Touch and raw current start around 0.08 to 0.10 and stay low. SVC stays well ahead in every condition. In imitation with all errors on, SVC still picks the right tray 0.93 to 0.98 of the time, against 0.76 for raw current and 0.69 for Current as Touch. For peg insertion, the Current as Touch policy collapses from about 0.97 to 0.06 when all errors are on. The SVC peg policies are still training, so their test is pending. Estimator v3 only wins back 0.01 under bias, so bias stays the open problem.

## Slide 34: The same estimator on a four-fingered hand

The same estimator, with no change except its threshold, works on a very different robot: a four-fingered LEAP hand on a UR5e arm. Contact detection per finger scores 0.94 to 0.96, the software force sensor placed 40 of 40 objects, and weighing error is 20 to 70 grams. One honest caveat: the force on each individual finger is not accurate, so I don't claim it.

## Slide 35: Limitations

Section nine: limitations, and how each can be overcome.

## Slide 36: What is not shown yet, and the way forward

The biggest limitation: there is no hardware, every number is simulated. The way forward is to run the same probing motions on a real ViperX, fit its motor model, and compare. Second, current bias is the weak spot. I tested learning it online in estimator v3, and it helped only slightly, so the next idea is to calibrate at rest and add a temperature model. Third, in the RL results the reach is scripted. A curriculum that starts late in the task and moves the start earlier is queued on the GPU. Fourth, only a few RL tasks carry the claim; peg insertion v2 adds a second one. Fifth, force on each finger of the hand is inaccurate, which needs per-finger calibration. And LIBERO's Panda has industrial motors, not hobby servos, so it should be re-rendered with the hobby-servo model.

## Slide 37: References

These are the main references: MuJoCo for the physics; Haddadin and De Luca, Manuelli and Tedrake, and Liang and Kroemer for contact sensing without force sensors; Current as Touch as the closest prior work; LIBERO, LEAP Hand and ALOHA for the benchmarks and hardware designs; and PPO, Stable-Baselines3 and residual RL for the learning side.

## Slide 38: Thank you

To sum up in three points. One: motor current alone can detect, locate and weigh contact, with no added sensor. Two: drawn into the camera image it raises imitation success from 0.72 to 0.91, matching perfect contact. Three: in reinforcement learning it is the only force signal that learns weight sorting and peg insertion on every seed. The honest caveat is that this is all simulation; the next step is a real ViperX. Thank you, I'm happy to take questions.
