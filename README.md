# Pinch Pilot

Control the Windows pointer with one hand and a standard webcam. Move your wrist
to aim, pinch your index finger to click or drag, and pinch your middle finger
to scroll without moving the pointer off the target.

## Controls

| Input | Action |
| --- | --- |
| Move your wrist with fingertips apart | Aim the pointer. Faster sweeps increase reach. |
| Thumb + index pinch | Press; release to click or drop. Hold and move to drag. |
| Thumb + middle pinch, then move your wrist vertically | Scroll the panel under the pointer. |
| Take your hand out of view | Release active input and pause aiming. |
| `Esc` | Quit, including when another app has focus. |

Calibrate click and scroll pinches at your normal working distance. You can also
enable `--click-mode dwell` for hold-to-click, or `--button-assist` for nearby
controls that expose bounds through Windows accessibility.

In default interactive mode, Escape is checked while waiting for camera frames.
After capture starts, a 250 ms gap between frames stops desktop input and
releases any button this app holds. The first frame gets up to two seconds.
Camera shutdown may still wait for a blocked USB driver call; synchronous
diagnostic mode and native camera initialization are outside this guard.

## Quick start

Requires Windows, Python 3.12, and a webcam. From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[vision]"
Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile models/hand_landmarker.task
.\.venv\Scripts\python.exe -m pinch_pilot --calibrate-pinches-and-run
```

With your fingertips apart, press **Space** in the calibration window. Follow
the three index-pinch and three middle-pinch prompts. Later launches reuse the
local profile: `python -m pinch_pilot` inside the virtual environment. Optional
practice targets: `python -m pinch_pilot.practice` in a second terminal.

Frames are processed locally. The separately downloaded model and saved pinch
profiles are not committed. The native mouse adapter targets the primary
monitor, and lighting, hand orientation, and occlusion affect tracking.

## Engineering

- [Vision](src/pinch_pilot/vision/) captures the latest webcam frame and uses
  MediaPipe hand landmarks. Timestamped observations enter the gesture logic.
- [Cursor tracking](src/pinch_pilot/cursor_tracking.py) smooths palm-relative
  wrist motion, changes gain with speed, and classifies index pinches. Separate
  [scroll logic](src/pinch_pilot/pinch_scroll.py) handles thumb-middle contact.
- [The Win32 adapter](src/pinch_pilot/windows_mouse.py) sends movement, button
  events and wheel input. The [runtime](src/pinch_pilot/cursor_runner.py) owns
  resource cleanup and releases active input when tracking is lost.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,vision]"
.\.venv\Scripts\python.exe -m pytest
```

[CI](.github/workflows/ci.yml) uses synthetic landmarks and mocked camera/window/
mouse interfaces. The tests cover click and scroll discrimination, calibration,
cleanup and hardware-boundary behavior without issuing native input events.
These checks do not measure physical gesture accuracy or response latency.

Optional timing reports omit custom model paths. Review copied terminal logs for
local file paths before sharing them.
