# Landing navigation through engine dust

In the last 35 m of a lunar landing the engine raises dust that hides the ground and moves across the image. A feature tracker follows the dust and reports a wrong velocity. This project simulates such descents and compares ways to fuse the camera with an inertial unit, an altimeter and a radar.

![One descent in light and heavy dust](figures/descent.gif)

Circles are tracks that follow the ground, crosses follow the dust.

## Results

RMS error of the horizontal velocity at touchdown, 30 simulated descents per dust density:

| | light | medium | heavy |
|---|---:|---:|---:|
| camera off in dust | 0.26 m/s | 0.26 m/s | 0.26 m/s |
| median of all tracks | 1.53 | 1.97 | 2.01 |
| consensus of at least 80 tracks | 0.14 | 0.18 | 0.21 |
| network that rejects dust, then consensus of 60 | 0.13 | 0.17 | 0.20 |
| radar, no camera | 0.04 | 0.05 | 0.04 |

![Results](figures/results.png)

- Using every track is far worse than having no camera.
- The network separates ground from dust with an AUC of 0.99, against 0.88 for the forward-backward check. It still improves the landing by less than 0.01 m/s over a rule that counts agreeing tracks. Knowing when to stop using the camera is what counts.
- A radar velocimeter solves the problem for landers that can carry one.

## How it works

Every track votes for a horizontal velocity. Tracks on the ground agree, tracks on dust point outwards and scatter. At 13 m only 3 tracks agree, and the camera has to be ignored:

![Votes for a velocity](figures/votes.png)

![Tracks at three altitudes](figures/dust.png)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt      # a C compiler is needed for the renderer
cd src
python run.py       # renders 58 flights (3 GB of cache in /tmp/dust), about 45 min on two cores
python figures.py
python explain.py   # votes.png; needs the cache of run.py
python animate.py   # descent.gif; needs the cache and ffmpeg
```

`results/reliability.pt` holds the trained network. Delete it to train again.

| file | purpose |
|---|---|
| `src/descent.py` | trajectory, camera, dust, IMU, altimeter |
| `src/tracking.py` | feature tracks and the network that rates them |
| `src/fusion.py` | Kalman filter and the ways to use the tracks |
| `src/run.py` | training, validation and test |

## Limits

The dust veil imitates how landing films look and is not computed from gas dynamics. Training and test flights come from the same simulator.

The topic is one of the open challenges listed in the SPRING Lab lecture of the course Space Robotic Systems, Sapienza University of Rome.
