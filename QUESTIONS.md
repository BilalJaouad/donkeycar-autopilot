# Questions people will ask, and the answers

A study guide for presenting the project. Each answer is short; the details are in `README.md`, `SETUP_NOTES.md` and `ML_PIPELINE.md`.

## The big picture

**What does the project do, in one sentence?**
A small CNN looks at the car's camera image and decides the steering and the speed, 20 times per second.

**Where do the training labels come from? Nobody drove the car by hand.**
From an automatic "expert" driver (`expert.py`). It cheats: it knows the car's exact position and the true centre line of the track (the simulator gives both). So it drives perfectly. We record the camera image together with what the expert decided. The CNN then learns to copy the expert from the image alone. This is **behavioural cloning**, a form of supervised learning: image → label.

**Why not drive by hand?**
It's slow, and a human makes inconsistent and noisy labels. The expert produces thousands of perfect, consistent labels in minutes, on any track, and we can re-record whenever we change something.

**So is the final car cheating too?**
No. In `race.py` only the CNN drives, and it receives only the image and the current speed. The track geometry there is just a referee that counts laps and mistakes; the model never sees it.

## The simulator

**What did we have to fix before we could start?** (`SETUP_NOTES.md` §1)
- **The camera settings were ignored.** They were sent before the car existed, so they must be sent after `car_loaded`.
- **Commands got lost.** The teacher's client keeps only one pending message, so a new command overwrote an unsent one.
- **Messages ending with a newline confused the simulator.**
- **The simulator's own `cte` (distance to the centre line) is sometimes completely wrong (−25, +52).** We compute our own in `track.py`.
- **Leaving a track destroys the connection,** so the code reconnects.

**How do you know all this?**
- We measured it with small scripted tests (`experiment.py`, `check_setup.py`).
- We read the simulator's own log file (`Player.log`).

**What are the signs?**

| quantity | range | sign |
|---|---|---|
| steering | −1..1 | **+ = right**, − = left |
| throttle | 0..1 | separate field from brake |
| brake | 0..1 | separate field from throttle |
| cte (our own) | — | + = the car is right of the centre line |

We never send throttle and brake together.

**What are the delays?**
The simulator sends a frame every 50 ms, and a command acts exactly one frame later.

**Units?**
The track's node coordinates are exactly 8 × the car's position units, on every track (measured).

## The expert

**How does the expert steer?**
With **pure pursuit**: pick a point on the centre line a bit ahead of the car (further ahead when faster), and steer along the circle arc that reaches it. Because it looks ahead, it starts turning before the curve.

**Is there a PID?**
No.
- Steering is geometric (pure pursuit).
- Speed: we compute the maximum safe speed at every point of the track from its curvature (`speed = √(grip / curvature)`), and slow down early enough before curves. The throttle then follows that target with a simple proportional rule plus a constant: `throttle = 0.25·target + (target − speed)`. That's the P of a PID, with no I and no D.

**How fast is it?**
- Top speed is 4 units/s.
- It takes curves with up to 5.5 units/s² of sideways acceleration. We measured that the car starts sliding at about 8.6.

## The data

**How much data?**
- About 41,500 recorded frames (62 runs).
- `generated_road` is excluded. After cleaning, the final model used about 30,400 frames for training and 5,700 for validation.
- Each run is 2 laps, so the number of images per run depends on the lap time: 2 laps × lap time × 20 images/s. That's why the folders have 350–800 images.

**What are `clean`, `noisy`, `dagger1..6`?**

| run | who drives | what it teaches |
|---|---|---|
| `clean` | the expert drives perfectly | how to drive well |
| `noisy` | the expert, but we randomly add a steering "push" for 0.1–0.4 s; the label stays the expert's correct answer | how to come back to the centre |
| `dagger1..6` | the CNN drives, and the expert only writes down what it would have done (in rounds 5 and 6, random steering pushes are also added to the CNN's driving) | how to fix the CNN's *own* mistakes |

**Why is `noisy` important?**
If the CNN only sees perfect driving, it has never seen the car off-centre. Then its first small error puts it in a situation it doesn't know, and the error grows. The pushes create those situations on purpose.

**What is DAgger, simply?**
"Let the student drive, and the teacher corrects every frame." After each round the CNN is retrained with the corrections. It was the most useful thing we did: mistakes went from about 20 to 2 over the 8 tracks.

**What did the cleaning remove?**
- **The first 10 frames of each run:** the car is still settling.
- **Frames around each time the car was put back on the road:** the image and the label don't match.
- **Collisions.**
- **Frames where the car is stopped.**
- **The whole `generated_road` track:** its images show only sand, no road at all, so nothing can be learned from them. It was 30% of our first dataset.

**How is the data split?**
- Validation = the first 15% of each lap on every track: curves the model never trained on.
- To test unseen tracks, we also trained once without `mini_monaco` and `warehouse`. The model drove `mini_monaco` cleanly without ever seeing it.

**Is it enough data?**
We think so, for this model.
- The validation error stopped improving after about 15 epochs.
- DAgger rounds helped much more than extra clean laps would have.
- Our remaining failures come from images that are ambiguous, not from too few images.

## The model

**What is the network?**
- **Layers:** 4 convolution layers (24, 32, 48, 64 filters, BatchNorm, ReLU), dropout, then 2 fully connected layers. 383k parameters.
- **Input:** the image, cropped and resized to 40×80, plus the current speed.
- **Output:** steering (tanh, −1..1) and a target speed (sigmoid × 5).

**Why crop the top of the image?**
The top is sky and walls: different on every track, and useless for driving.

**Why predict a target speed and not the throttle?**
The image can show "a curve is coming, go slower", but not the right pedal position, which depends on the current speed. The throttle is then computed from target vs current speed, with the same rule the expert uses.

**Is the speed input needed?**
Probably not. A camera-only version of race3 (`race3_cam.pt`) drove just as well. For the final model there is a camera-only backup, `race5_cam.pt`, in case the teacher forbids telemetry.

**Loss, optimiser?**
- Loss: MSE on steering + MSE on target speed.
- Optimiser: Adam with a learning rate that decreases along a cosine curve.
- Training: 20 epochs. We keep the epoch with the best validation loss.

**How long does training take?**
About 30 minutes on a 2-core laptop CPU. One decision takes 4.4 ms (the budget is 50 ms).

**Data augmentation?** (training batches only, random every batch)
- **Mirror the image left/right and negate the steering.** A mirrored left turn is a right turn, so this doubles the useful data for free.
- **Brightness, contrast, colour changes, swapping the colour channels, grey-scale:** every track has different colours, so the network must learn the *shape* of the road and its lines, not their colour.
- **A little pixel noise.**

## Results and problems

**How good is it?**
- The final model, **race5**, passed the race test on all 8 tracks: 13 runs out of 13, 39 perfect laps out of 39. The race test is `race.py`: 3 laps, nobody helps.
- Lap times: circuit_launch about 14.3 s, mini_monaco about 19.0 s, about half a second from the expert.

**What's the difference between `drive.py` and `race.py`?**
- `drive.py` puts the car back on the road when it leaves it, and counts an "intervention". That's good for recording data, and to see where mistakes happen.
- `race.py` gives no help. The car starts where the simulator puts it, and a crash stays a crash. That's what the evaluation looks like.

**Why did you need race4 and race5 if race3 was already "clean"?**
- race3 had 0 interventions on circuit_launch with `drive.py`. But in `race.py`, it crashed into the wall in all 3 runs.
- In one S-bend the steering swings a bit more every time (weaving). Sometimes the swing is just big enough to touch the wall. With help, you never saw it.
- So we did 2 more DAgger rounds, where the CNN drives with random steering pushes added (dagger5, dagger6). The last one focused on generated_track and mountain_track, where race4 still made mistakes.

**What is still weak?**
- **The S-bend on `circuit_launch`:** race5 passes it, but gets to 0.65 from the centre, and the edge is at 0.75.
- **A track that is not in this simulator:** we can't test it.
- **Speed:** the model is only as fast as the expert (top speed 4).

**How do you know a "mistake" is a real one?**
- For every track we put the car at known distances from the centre and looked at the camera images. That's how we found the road edges (`ROAD` in `drive.py`).
- Two of them we only found tonight. On generated_track, the right edge is at about +0.41 (at +0.45 the car is on the grass). On mountain_track, the left side of one corner is wider than we thought.

**What would you try next?**
- 2–3 stacked frames, so the network sees motion.
- A faster expert.
- Training without some tracks and testing on them again, to measure generalisation better.

## The evaluation
- 3 perfect laps on 3 tracks: `circuit_launch`, `mini_monaco`, and one chosen on the day. So the model has to work on any track.
- To run it: `python race.py --scene mini_monaco` (3 laps and model race5 are the defaults).
- On a track we never saw: add `--speed-scale 0.9` to be a bit safer.
