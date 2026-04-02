#!/usr/bin/env python3
"""Drive a comma openpilot car with your own policy.

Usage:
  uv run autopilot.py --ip <COMMA_IP>
  uv run autopilot.py --ip <COMMA_IP> --policy my_policy.py --checkpoint my_model.pt
  uv run autopilot.py --ip <COMMA_IP> --dangerously-skip-permissions
"""

import os, sys, time, argparse, signal, threading, collections, importlib.util

import zmq, av, cv2, numpy as np, capnp

_CEREAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cereal")
_log = capnp.load(os.path.join(_CEREAL_DIR, "log.capnp"), imports=[_CEREAL_DIR])
Event = _log.Event


def _fnv1a_hash(s):
    h = 0xcbf29ce484222325
    for c in s:
        h ^= ord(c)
        h = (h * 0x100000001b3) & 0xffffffffffffffff
    return h

def get_service_port(endpoint):
    return 8023 + (_fnv1a_hash(endpoint) % (65535 - 8023))


class ZmqPublisher:
    def __init__(self, endpoint="testJoystick"):
        self.port = get_service_port(endpoint)
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PUB)
        self.sock.bind(f"tcp://*:{self.port}")
        time.sleep(0.2)
        print(f"pub {endpoint} on port {self.port}")

    def send_joystick(self, accel, steer, cancel=False):
        msg = Event.new_message()
        msg.logMonoTime = int(time.monotonic() * 1e9)
        msg.valid = True
        js = msg.init("testJoystick")
        axes = js.init("axes", 2)
        axes[0], axes[1] = float(accel), float(steer)
        buttons = js.init("buttons", 1)
        buttons[0] = cancel
        self.sock.send(msg.to_bytes())

    def close(self):
        self.sock.close()
        self.ctx.term()


class VideoStream:
    V4L2_BUF_FLAG_KEYFRAME = 8

    def __init__(self, device_ip, service="wideRoadEncodeData"):
        self.device_ip = device_ip
        self.service = service
        self.port = get_service_port(service)
        self.codec_name = "h264" if "livestream" in service else "hevc"
        self.latest_frame = None
        self._lock = threading.Lock()
        self._thread = None
        self.frame_count = 0
        self.running = False

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        ctx = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.connect(f"tcp://{self.device_ip}:{self.port}")
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.setsockopt(zmq.RCVTIMEO, 5000)
        sock.setsockopt(zmq.RCVHWM, 30)

        codec, seen_iframe = None, False
        while self.running:
            try:
                raw = sock.recv()
                with _log.Event.from_bytes(raw) as evt:
                    ed = getattr(evt, self.service)
                    header, data = bytes(ed.header), bytes(ed.data)

                    if not seen_iframe:
                        if not (ed.idx.flags & self.V4L2_BUF_FLAG_KEYFRAME):
                            continue
                        detected = self.codec_name
                        for i in range(len(header) - 4):
                            if header[i:i+4] == b'\x00\x00\x00\x01':
                                nal = header[i+4]
                                if ((nal >> 1) & 0x3F) in (32, 33, 34): detected = "hevc"
                                elif (nal & 0x1F) in (7, 8): detected = "h264"
                                break
                        codec = av.CodecContext.create(detected, "r")
                        seen_iframe = True
                        print(f"keyframe: {detected} {ed.width}x{ed.height}")

                    for frame in codec.decode(av.packet.Packet((header + data) if header else data)):
                        with self._lock:
                            self.latest_frame = frame.to_ndarray(format="bgr24")
                            self.frame_count += 1

            except zmq.Again:
                print("video timeout")
            except Exception as e:
                if seen_iframe and "Invalid data" in str(e):
                    seen_iframe, codec = False, None
                else:
                    print(f"video err: {e}")
                    time.sleep(0.1)

        sock.close()
        ctx.term()

    def get_frame(self):
        with self._lock:
            return self.latest_frame

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=3)


def load_policy(path, ckpt, device):
    spec = importlib.util.spec_from_file_location("policy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Policy(ckpt, device)


running = True

def main():
    global running

    p = argparse.ArgumentParser()
    p.add_argument("--ip", required=True)
    p.add_argument("--policy", default="example_policy.py")
    p.add_argument("--checkpoint", default="checkpoint.pt")
    p.add_argument("--dangerously-skip-permissions", action="store_true")
    p.add_argument("--stream", default="wideRoadEncodeData")
    p.add_argument("--frame-size", default="320x180")
    p.add_argument("--ctx-frames", type=int, default=8)
    p.add_argument("--frame-skip", type=int, default=2)
    args = p.parse_args()

    W, H = [int(x) for x in args.frame_size.split("x")]

    import torch
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    policy = load_policy(args.policy, args.checkpoint, device)
    video = VideoStream(args.ip, service=args.stream)
    video.start()

    publisher = None
    if args.dangerously_skip_permissions:
        print("\n*** SENDING TO CAR ***\n")
        publisher = ZmqPublisher("testJoystick")

    def shutdown(sig=None, frame=None):
        global running
        running = False
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    buf_size = (args.ctx_frames - 1) * args.frame_skip + 1
    frame_buf = collections.deque(maxlen=buf_size)
    last_count = 0

    try:
        while running:
            frame = video.get_frame()
            if frame is None or video.frame_count == last_count:
                time.sleep(0.005)
                continue
            last_count = video.frame_count

            rgb = frame[:, :, ::-1].copy()
            if rgb.shape[0] != H or rgb.shape[1] != W:
                rgb = cv2.resize(rgb, (W, H))
            frame_buf.append(rgb)

            if len(frame_buf) < buf_size:
                print(f"\rbuffering {len(frame_buf)}/{buf_size}", end="", flush=True)
                continue

            ctx = [frame_buf[i * args.frame_skip] for i in range(args.ctx_frames)]
            t0 = time.perf_counter()
            curvature, a_ego = policy.predict(ctx)
            dt = (time.perf_counter() - t0) * 1000

            print(f"\rcurv={curvature:+.5f}  aEgo={a_ego:+.3f}  {dt:.1f}ms  {1000/dt:.0f}fps", end="", flush=True)

            # draw
            disp = frame.copy()
            dH, dW = disp.shape[:2]
            cx = dW // 2
            pts = [(int(cx + curvature * 3000 * t * t), int(dH - t * dH * 0.6)) for t in np.linspace(0, 1, 40)]
            for j in range(len(pts) - 1):
                cv2.line(disp, pts[j], pts[j+1], (0, 255, 0), 2)

            bar_x, bar_cy = dW - 30, dH // 2
            bar_len = int(np.clip(a_ego / 2.0, -1, 1) * (dH // 3))
            col = (0, 255, 0) if a_ego >= 0 else (0, 0, 255)
            if bar_len >= 0:
                cv2.rectangle(disp, (bar_x, bar_cy - bar_len), (bar_x + 12, bar_cy), col, -1)
            else:
                cv2.rectangle(disp, (bar_x, bar_cy), (bar_x + 12, bar_cy - bar_len), col, -1)
            cv2.line(disp, (bar_x - 2, bar_cy), (bar_x + 14, bar_cy), (255, 255, 255), 1)
            cv2.putText(disp, f"curv={curvature:+.5f}  aEgo={a_ego:+.3f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(disp, f"{dt:.1f}ms  {1000/dt:.0f}fps", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Autopilot", disp)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            if publisher:
                publisher.send_joystick(float(a_ego), float(curvature))

    finally:
        running = False
        video.stop()
        if publisher: publisher.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
