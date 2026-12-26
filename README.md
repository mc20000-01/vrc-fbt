# vrc-fbt

Camera-based full-body tracking for VRChat on Linux: MediaPipe pose landmarks
are turned into OSC tracker messages and sent to VRChat's inbound OSC port
(9000 by default). Ships with a fake-data mode for testing and a one-command
SlimeVR Server installer.

## Install

```sh
./install-fbt.sh            # or: ./install-fbt.sh update
```

The script installs itself to `~/.local/share/vrc-fbt/self-installer.sh` and
then:

1. creates a Python 3.12 venv with `uv` and installs `mediapipe==0.10.21`,
   `opencv-python` and `python-osc`;
2. writes the tracker (`~/.local/share/vrc-fbt/fbt.py`) and downloads the
   MediaPipe pose models (`lite` and `full`) to `~/.local/share/vrc-fbt/models/`;
3. writes the `fbt` / `vrc-fbt` launchers and a desktop entry;
4. downloads the latest SlimeVR Server AppImage from its GitHub releases (or
   falls back to the `slimevr-bin` AUR package via `paru`/`yay`).

Enable OSC in VRChat (Action Menu → Options → OSC → Enabled) and make sure the
headset and the PC are on the same network.

## Usage

```sh
fbt fake [QUEST_IP] [--height 1.70] [--points 8]   # synthetic 8-point + head
fbt cam  [QUEST_IP] --cam 0 [--rot 1]             # one camera (GPU auto)
fbt cam  [QUEST_IP] --cams 0,1,2 [--rot 2,4,1]    # merged multi-camera
fbt cam  [QUEST_IP] --cam 0 --model lite          # faster model
slimevr-server                                    # launch SlimeVR
fbt update                                        # update script + SlimeVR
```

The Quest IP is remembered in `~/.config/vrc-fbt/ip`; omit the argument and
you will be prompted (and the answer cached). That file is machine-local and
ignored by git.

Tracker layout: hip, left/right foot, chest, left/right knee, left/right
elbow — 3, 4, 6 or 8 points via `--points`. `--no-head` disables the head
alignment messages. `--rot` rotates each camera (1 = 90° cw, 2 = 180°,
3 = 270°, 4 = none). In multi-camera mode stand still in view of every camera
at start, or press `c` in the preview to re-sync.

Useful knobs: `--smooth 0.0..0.9`, `--cam`/`--cams`, `--sync-frames`,
`--preview-width`, `--preview-fps`, `--no-preview`, `--port`.

Speed/GPU knobs:

- `--model lite|full|heavy` (default `full`). `lite` is about 35% faster than
  `full`; `heavy` is much slower.
- `--delegate auto|cpu|gpu` (default `auto`). `auto` uses the GPU for one
  camera and CPU worker threads for several cameras (the Intel GPU is shared,
  so parallel CPU threads scale better with 2+ cameras). If the GPU fails,
  the tracker falls back to CPU automatically.
- `--cap-width 640 --cap-height 480` (defaults). Lower capture resolution
  means less USB data and less CPU for preview; the pose model downsizes its
  input anyway.
- `--preview-fps 15` (default). Set `0` to draw every frame, or use
  `--no-preview` for the lowest latency.

## How it works

`fbt.py` reads frames (one or several cameras, optionally synced), runs
MediaPipe Pose (Tasks API, video/tracking mode), keeps landmarks 11–32
(shoulders down — the face is excluded), applies exponential smoothing, and
sends `/tracking/trackers/<n>/<position|rotation>` plus head alignment over UDP
OSC with `python-osc`. `--fake` replaces the camera with a synthetic skeleton
so you can verify the OSC path without a webcam.

Each camera has its own capture thread and inference thread. Capture always
overwrites a one-frame slot, so the tracker processes the newest frame instead
of a queued stale one; this cuts latency when the camera or inference is slow.
Multiple cameras run inference in parallel threads.

## Camera placement (camera on the floor)

Numbers below are for a 1.68 m (5 ft 6 in) person, standing feet together,
with 12 cm of extra margin above the head and the camera lens 5 cm above the
floor. All distances are measured from the person's feet to the camera on the
floor. `tilt` is the angle up from horizontal so the middle of the view is at
half your height.

| Camera (diagonal FOV, aspect) | Vertical FOV | Min distance (body fills 90% of view) | Recommended (~70% of view) | Far limit (~40% of view) | Tilt up at recommended |
| --- | --- | --- | --- | --- | --- |
| 60° diag, 4:3 (cheap/old webcam) | 38.2° | 2.66 m | **3.59 m** (11.8 ft) | 6.59 m | 12.6° |
| 65° diag, 16:9 (typical laptop webcam) | 34.7° | 2.99 m | **4.00 m** (13.1 ft) | 7.28 m | 11.4° |
| 70° diag, 16:9 (typical laptop webcam) | 37.9° | 2.69 m | **3.62 m** (11.9 ft) | 6.64 m | 12.5° |
| 78° diag, 16:9 (Logitech C920 class) | 43.3° | 2.26 m | **3.10 m** (10.2 ft) | 5.77 m | 14.2° |
| 90° diag, 16:9 (wide webcam) | 52.2° | 1.73 m | **2.46 m** (8.1 ft) | 4.72 m | 17.1° |

Notes:

- "Min distance" is the closest the camera can be before feet or head are
  cropped (5% margin top and bottom). Getting closer than that loses tracking
  of the feet or head.
- "Recommended" is where you fill about 70% of the frame height (about 336 px
  tall at 640×480). That is the sweet spot for MediaPipe: big enough for
  accurate feet/knees, with room for arms above the head and stepping.
- "Far limit" is where you are only about 40% of the frame height (~192 px at
  640×480). Tracking still works, but feet and knee positions get rougher.
- Horizontal room is not a problem: at the recommended distance the view is
  3.3–4.5 m wide, enough for full arm span (~1.7 m).
- Camera FOV is usually quoted diagonally. For a 16:9 camera, VFOV is about
  half the diagonal number; for 4:3, use the table row or the formula below.
- Built-in laptop webcams usually have fixed focus near 50 cm and are often
  65–70° diagonal. At 3–4 m on the floor the image may be blurry. Check the
  focus in the preview; an external autofocus webcam (78° diagonal, focus from
  a few cm to infinity) is a better fit for floor placement.

Formula, if you want to check another height `H` (in meters including margin)
or lens height `c` (m) and camera vertical FOV `VFOV`:

```
span(D) = atan((H - c) / D) + atan(c / D)     # total vertical angle needed
fit:    span(D) <= VFOV * 0.90                # 5% margin top and bottom
fill:   span(D) ≈ VFOV * 0.70                 # recommended distance
tilt  = atan((H / 2 - c) / D)                 # degrees up from horizontal
width = 2 * D * tan(HFOV / 2)                 # visible width at distance D
```

For 16:9, `VFOV = 2 * atan(tan(HFOV / 2) * 9 / 16)` and the diagonal gives
`VFOV = 2 * atan(tan(DFOV / 2) / sqrt(16² + 9²) * 9)` (with aspect ratio in
the same units).

`fbt.py`, the launchers and the desktop entry are generated by
`install-fbt.sh`; edit the script, not the installed copy, if you want changes
to persist across updates.

## Requirements

Arch-oriented (`pacman`/`uv`), but the tracker itself is plain Python. A
webcam, VRChat with OSC enabled, and optionally the SlimeVR Server AppImage.

## Not in this repo

No AppImage binary, no virtualenv, and no stored headset IP — those are
per-machine artifacts and are gitignored.

## License

MIT — see [LICENSE](LICENSE).
