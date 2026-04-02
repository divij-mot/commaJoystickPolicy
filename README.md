# comma-autopilot

Drive a comma openpilot car with your own policy. Pulls video from the car, runs your model, sends steering + acceleration back.

## Install

```bash
uv sync
```

## Write your policy

Copy `example_policy.py` and implement `predict()`:

```python
class Policy:
    def __init__(self, checkpoint_path: str, device: str):
        # load your model

    def predict(self, frames: list[np.ndarray]) -> tuple[float, float]:
        # frames: 8 RGB uint8 arrays (H,W,3)
        # return (curvature in 1/m, acceleration in m/s²)
        return curvature, a_ego
```

## Comma setup (3 SSH terminals)

```bash
# Terminal 1: export video
cd /data/openpilot && cereal/messaging/bridge

# Terminal 2: import joystick from laptop
cd /data/openpilot && cereal/messaging/bridge <LAPTOP_IP> testJoystick

# Terminal 3: run patched joystickd (accepts raw physical units)
cd /data/openpilot && python tools/joystick/joystickd.py
```

First time only — copy patched joystickd to comma:
```bash
ssh comma@<COMMA_IP> "cp /data/openpilot/tools/joystick/joystickd.py /data/openpilot/tools/joystick/joystickd_original.py"
scp joystickd_patched.py comma@<COMMA_IP>:/data/openpilot/tools/joystick/joystickd.py
```

## Run

```bash
# Console only — watch predictions
uv run autopilot.py --ip <COMMA_IP> --policy my_policy.py --checkpoint my_model.pt

# Send to car
uv run autopilot.py --ip <COMMA_IP> --policy my_policy.py --checkpoint my_model.pt --dangerously-skip-permissions
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--ip` | required | Comma device IP |
| `--policy` | `example_policy.py` | Path to your policy file |
| `--checkpoint` | `checkpoint.pt` | Path to model weights |
| `--stream` | `wideRoadEncodeData` | Video topic |
| `--frame-size` | `320x180` | Resize frames before policy |
| `--ctx-frames` | `8` | Number of context frames |
| `--frame-skip` | `2` | Spacing between context frames |
| `--dangerously-skip-permissions` | off | Actually send commands to car |

## What the policy outputs

- **curvature** (1/m): positive = turn right. Typical range: -0.15 to +0.15. Parking turns ~0.14.
- **aEgo** (m/s²): positive = accelerate, negative = brake. Range: -4 to +4.

The patched joystickd on the comma takes these raw values and converts curvature to a steering angle using the car's vehicle model at the current speed. Panda firmware enforces hardware safety limits regardless.
