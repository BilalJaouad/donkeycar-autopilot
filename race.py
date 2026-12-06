"""
race.py - the race test: ONLY the CNN drives, nobody helps it.

    python race.py --scene circuit_launch
    python race.py --scene mini_monaco --laps 3 --model models/race5.pt

Difference with drive.py: drive.py puts the car back on the road when it
leaves it (useful to record data, but it hides crashes). Here there is no
help at all: the car starts where the simulator spawns it and if it crashes
it stays crashed. That is what will happen on evaluation day.

The track geometry (track.py) is only used as a "referee" to count laps and
to notice when the car leaves the road. The model never sees it.
A lap is "perfect" if the car never left the road and never hit anything.
"""
import argparse
import base64
import json
import os
import time

from config import CAMERA, HOST, PORT
from drive import ROAD, settle
from model import ModelDriver
from simlink import SimLink, decode_image
from track import load_track

p = argparse.ArgumentParser()
p.add_argument("--scene", default="circuit_launch")
p.add_argument("--laps", type=int, default=3)
p.add_argument("--model", default="models/race5.pt")
p.add_argument("--speed-scale", type=float, default=1.0, help="drive slower, e.g. 0.9")
p.add_argument("--smooth", type=float, default=0.0, help="steering smoothing, 0 = off, e.g. 0.3")
p.add_argument("--log", default=None, help="log name (default: race_<scene>)")
p.add_argument("--images", action="store_true", help="also save every camera image in logs/<log>/")
a = p.parse_args()
name = a.log or "race_" + a.scene
if a.images:
    os.makedirs(f"logs/{name}", exist_ok=True)

driver = ModelDriver(a.model, a.speed_scale, a.smooth)
link = SimLink(HOST, PORT)
first = link.start(a.scene, CAMERA)
track = load_track(link, a.scene, first["totalNodes"])   # referee only
left_edge, right_edge = ROAD.get(a.scene, (-0.41, 0.41))
link.reset_car()
settle(link)   # wait until the car is still on the start line

print(f"race on {a.scene}, {a.laps} laps, model {a.model}")
laps = []            # one dict per finished lap
off_road = False     # are we off the road right now
mistakes = []        # (frame, what) for the current lap
progress, last_s, lap_start, frame, stuck = 0.0, None, 0, 0, 0
log = open(f"logs/{name}.jsonl", "w")
t_end = time.perf_counter() + 60 * a.laps   # give up if it takes too long

while len(laps) < a.laps and time.perf_counter() < t_end:
    m = link.get(2.0)
    if m is None:
        print("no telemetry for 2 s, stopping")
        break
    if m.get("msg_type") != "telemetry":
        continue

    # the CNN decides from the image (+ speed)
    steering, throttle, brake, v_target = driver.act(decode_image(m), m["speed"])
    link.control(steering, throttle, brake)

    # --- referee part (the model does not use any of this) ---
    where = track.locate(m["pos_x"], m["pos_z"])
    cte = where["cte"] / track.scale          # distance to the centre line, pos units
    now_off = not (left_edge <= cte <= right_edge)
    if now_off and not off_road:
        mistakes.append((frame, f"off road (cte {cte:+.2f})"))
    off_road = now_off
    if m["hit"] not in ("none", "collision_with_starting_line"):
        mistakes.append((frame, f"hit {m['hit']}"))
    stuck = stuck + 1 if m["speed"] < 0.05 and frame > 40 else 0
    if stuck > 60:   # 3 seconds without moving: the race is over for us
        mistakes.append((frame, "stuck"))
        print("car is stuck, stopping")
        break

    # lap counting with the distance driven along the track
    if last_s is not None:
        ds = where["s"] - last_s
        ds -= track.length * round(ds / track.length)   # passing the start line
        progress += ds
    last_s = where["s"]
    if progress >= track.length * (len(laps) + 1):
        lap = {"lap": len(laps) + 1, "seconds": round((frame - lap_start) * 0.05, 2),
               "perfect": len(mistakes) == 0, "mistakes": mistakes}
        laps.append(lap)
        print("lap", lap)
        lap_start, mistakes = frame, []

    log.write(json.dumps({"frame": frame, "speed": m["speed"], "steering": steering,
                          "throttle": throttle, "brake": brake, "v_target": v_target,
                          "cte": cte, "seg": where["segment"], "hit": m["hit"], "lap": len(laps)}) + "\n")
    if a.images:
        with open(f"logs/{name}/{frame:06d}.jpg", "wb") as img:
            img.write(base64.b64decode(m["image"]))
    frame += 1

link.control(0, 0, 1.0)
time.sleep(0.2)
link.close()
log.close()

print()
print(f"===== {a.scene}: {len(laps)}/{a.laps} laps finished")
for lap in laps:
    print(f"lap {lap['lap']}: {lap['seconds']:6.2f} s  {'PERFECT' if lap['perfect'] else 'mistakes: ' + str(lap['mistakes'])}")
if mistakes:
    print("unfinished lap mistakes:", mistakes)
print("RESULT:", "PASS" if len(laps) == a.laps and all(l["perfect"] for l in laps) else "FAIL")
