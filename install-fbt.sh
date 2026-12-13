#!/usr/bin/env bash
set -euo pipefail

APP="$HOME/.local/share/vrc-fbt"
BIN="$HOME/.local/bin"
CFG="$HOME/.config/vrc-fbt"
DESKTOP_DIR="$HOME/.local/share/applications"

mkdir -p "$APP" "$BIN" "$CFG" "$DESKTOP_DIR"

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv via pacman..."
    sudo pacman -S --needed --noconfirm uv
  fi
}

setup_venv() {
  ensure_uv
  cd "$APP"
  if [ ! -d "$APP/venv" ]; then
    uv venv --python 3.12 "$APP/venv"
  fi
  uv pip install --python "$APP/venv/bin/python" --upgrade \
    "mediapipe==0.10.21" opencv-python python-osc
}

install_or_update_slimevr() {
  local mode="${1:-install}"
  local appimage_path="$APP/SlimeVR.AppImage"
  local launcher_path="$BIN/slimevr-server"
  local desktop_path="$DESKTOP_DIR/slimevr-server.desktop"

  if command -v curl >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    echo "Fetching SlimeVR Server AppImage from latest GitHub release ($mode)..."
    local download_url
    download_url="$(python3 - <<'PYEOF'
import json, urllib.request
req = urllib.request.Request(
    "https://api.github.com/repos/SlimeVR/SlimeVR-Server/releases/latest",
    headers={"User-Agent": "vrc-fbt-arch-script"}
)
with urllib.request.urlopen(req, timeout=20) as resp:
    data = json.load(resp)
for asset in data.get("assets", []):
    name = asset.get("name", "").lower()
    if name.endswith(".appimage") and ("amd64" in name or "x86_64" in name or "linux" in name):
        print(asset["browser_download_url"])
        break
PYEOF
)"
    if [ -n "$download_url" ]; then
      curl -fL --progress-bar "$download_url" -o "${appimage_path}.tmp"
      chmod +x "${appimage_path}.tmp"
      mv "${appimage_path}.tmp" "$appimage_path"

      cat > "$launcher_path" <<'SLIMEEOF'
#!/usr/bin/env bash
set -euo pipefail
APPIMAGE="$HOME/.local/share/vrc-fbt/SlimeVR.AppImage"
if [ ! -x "$APPIMAGE" ]; then
  echo "SlimeVR AppImage not found at $APPIMAGE. Run: fbt install" >&2
  exit 1
fi
exec "$APPIMAGE" "$@"
SLIMEEOF
      chmod +x "$launcher_path"

      cat > "$desktop_path" <<SDEOF
[Desktop Entry]
Name=SlimeVR Server
Comment=SlimeVR Full Body Tracking Server
Exec=$launcher_path
Icon=application-x-executable
Terminal=false
Type=Application
Categories=Utility;Game;
SDEOF
      echo "SlimeVR Server ready at $appimage_path (run 'slimevr-server' to launch)."
      return 0
    fi
  fi

  for helper in paru yay; do
    if command -v "$helper" >/dev/null 2>&1; then
      echo "Falling back to $helper for slimevr-bin..."
      "$helper" -S --needed --noconfirm slimevr-bin
      return 0
    fi
  done

  echo "Could not auto-download SlimeVR AppImage and no AUR helper (paru/yay) found." >&2
  return 1
}

write_tracker_script() {
  cat > "$APP/fbt.py" <<'PYEOF'
import argparse
import math
import sys
import time
import cv2
import numpy as np
import mediapipe as mp
from pythonosc.udp_client import SimpleUDPClient


# Tracker index layout (VRChat supports up to 8 body trackers + optional head):
# 1: Hip | 2: Left Foot | 3: Right Foot | 4: Chest
# 5: Left Knee | 6: Right Knee | 7: Left Elbow | 8: Right Elbow
POINT_PRESETS = {
    3: [1, 2, 3],
    4: [1, 2, 3, 4],
    6: [1, 2, 3, 4, 5, 6],
    8: [1, 2, 3, 4, 5, 6, 7, 8],
}

# Landmarks 11..32 = shoulders down to feet (face points excluded for cam alignment)
KEY = slice(11, 33)
VIS_MIN = 0.6
MIN_COMMON = 6

# --rot values: 1 = 90 cw, 2 = 180, 3 = 270 cw, 4 (or 0) = none
ROT_CODES = {
    1: cv2.ROTATE_90_CLOCKWISE,
    2: cv2.ROTATE_180,
    3: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VRChat 8-point + Head OSC tracker streamer")
    p.add_argument("ip", help="Target Quest / VRChat IP address")
    p.add_argument("--port", type=int, default=9000, help="VRChat inbound OSC UDP port (default: 9000)")
    p.add_argument("--fake", action="store_true", help="Stream synthetic 8-point + head data")
    p.add_argument("--points", type=int, choices=[3, 4, 6, 8], default=8,
                   help="Number of body trackers to send: 3, 4, 6, or 8 (default: 8)")
    p.add_argument("--no-head", action="store_true", help="Do not send /tracking/trackers/head/* alignment")
    p.add_argument("--fps", type=float, default=60.0, help="Update rate for --fake mode (default: 60)")
    p.add_argument("--cam", default="0",
                   help="Single camera index or IP cam URL (camera mode)")
    p.add_argument("--cams", default=None,
                   help="Comma-separated camera indices/URLs to merge, e.g. '0,1,2'. "
                        "Overrides --cam and produces a taller stacked preview. "
                        "The first camera is the reference the others are aligned to.")
    p.add_argument("--rot", default="",
                   help="Per-camera rotation, comma-separated in the same order as the cams: "
                        "1 = 90 deg clockwise, 2 = 180, 3 = 270, 4 (or 0) = none. "
                        "Example: --cams 0,1 --rot 2,4. Missing entries mean no rotation.")
    p.add_argument("--sync-frames", type=int, default=10,
                   help="Multi-cam: frames used to align cams 2+ to cam 1 at start "
                        "(default: 10, 0 disables). Press 'c' in the preview to redo.")
    p.add_argument("--height", type=float, default=1.70, help="Your real height in meters (default: 1.70)")
    p.add_argument("--smooth", type=float, default=0.5, help="Smoothing factor 0.0..0.9 (default: 0.5)")
    p.add_argument("--no-preview", action="store_true", help="Disable OpenCV preview window (camera mode)")
    p.add_argument("--auto-match", action=argparse.BooleanOptionalAction, default=True,
                   help="Probe first frame of each cam and letterbox/crop everything to the "
                        "largest native resolution (default: on; disable with --no-auto-match)")
    p.add_argument("--auto-match-mode", choices=["letterbox", "crop"], default="letterbox",
                   help="How to fit smaller/differently-shaped cams into the reference frame")
    p.add_argument("--border", type=int, default=2,
                   help="Pixel border drawn around each camera strip (default: 2; 0 disables)")
    p.add_argument("--border-color", default="#000000",
                   help="Border color as '#RRGGBB' or 'B,G,R' (default: black)")
    p.add_argument("--preview-width", type=int, default=None,
                   help="Override strip width. When auto-match is on and this is omitted, "
                        "strips use the largest native cam resolution. When auto-match is off, "
                        "defaults to 960.")
    return p


def send_frame(client: SimpleUDPClient, trackers: dict, head: tuple | None, active_ids: list[int]) -> None:
    if head is not None:
        h_pos, h_rot = head
        client.send_message("/tracking/trackers/head/position", [round(v, 4) for v in h_pos])
        client.send_message("/tracking/trackers/head/rotation", [round(v, 4) for v in h_rot])

    for idx in active_ids:
        if idx in trackers:
            pos, rot = trackers[idx]
            client.send_message(f"/tracking/trackers/{idx}/position", [round(v, 4) for v in pos])
            client.send_message(f"/tracking/trackers/{idx}/rotation", [round(v, 4) for v in rot])


def send_fake_loop(client: SimpleUDPClient, height: float, fps: float, active_ids: list[int], send_head: bool) -> None:
    interval = 1.0 / max(fps, 1.0)
    t0 = time.monotonic()
    hip_h = height * 0.53
    chest_h = height * 0.74
    head_h = height * 0.93
    knee_h = height * 0.28
    foot_h = 0.06
    elbow_h = height * 0.68

    print(f"[FAKE OSC] Streaming {len(active_ids)} trackers{' + head' if send_head else ''} "
          f"to {client._address}:{client._port} at {fps} Hz (Ctrl+C to stop)")

    while True:
        t = time.monotonic() - t0
        sway_x = 0.05 * math.sin(t * 1.4)
        bob_y = 0.025 * math.sin(t * 2.8)
        sway_z = 0.03 * math.cos(t * 1.4)
        yaw_deg = math.degrees(0.12 * math.sin(t * 1.4))

        l_phase = math.sin(t * 2.2)
        r_phase = -l_phase
        l_lift = max(0.0, l_phase)
        r_lift = max(0.0, r_phase)

        trackers = {
            1: ([sway_x, hip_h + bob_y, sway_z], [0.0, yaw_deg, 0.0]),
            2: ([-0.13 + sway_x, foot_h + 0.14 * l_lift, 0.20 * l_phase + sway_z],
                [math.degrees(-0.25 * l_lift), yaw_deg, 0.0]),
            3: ([0.13 + sway_x, foot_h + 0.14 * r_lift, 0.20 * r_phase + sway_z],
                [math.degrees(-0.25 * r_lift), yaw_deg, 0.0]),
            4: ([sway_x * 1.1, chest_h + bob_y, sway_z * 1.1], [0.0, yaw_deg, 0.0]),
            5: ([-0.13 + sway_x, knee_h + 0.09 * l_lift, 0.14 * l_phase + 0.04 + sway_z],
                [math.degrees(0.2 * l_lift), yaw_deg, 0.0]),
            6: ([0.13 + sway_x, knee_h + 0.09 * r_lift, 0.14 * r_phase + 0.04 + sway_z],
                [math.degrees(0.2 * r_lift), yaw_deg, 0.0]),
            7: ([-0.26 + sway_x, elbow_h + bob_y, -0.14 * l_phase + sway_z],
                [0.0, yaw_deg, -15.0]),
            8: ([0.26 + sway_x, elbow_h + bob_y, -0.14 * r_phase + sway_z],
                [0.0, yaw_deg, 15.0]),
        }

        head = ([sway_x * 1.15, head_h + bob_y, sway_z * 1.15], [0.0, yaw_deg, 0.0]) if send_head else None
        send_frame(client, trackers, head, active_ids)
        time.sleep(interval)


def _parse_cams(args) -> list:
    raw = args.cams if args.cams else args.cam
    cams = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        cams.append(int(part) if part.isdigit() else part)
    return cams


def _parse_rots(raw: str, count: int) -> list[int]:
    """'2,4' -> [2, 0] style list (values mod 4), padded with 0 to `count`."""
    vals: list[int] = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            vals.append(0)
            continue
        v = int(part)
        if v < 0 or v > 4:
            raise ValueError(f"bad --rot value {v}: use 1-4 (1=90, 2=180, 3=270, 4=none)")
        vals.append(v % 4)
    while len(vals) < count:
        vals.append(0)
    return vals[:count]


def apply_rot(frame, k: int):
    k = k % 4
    if k == 0:
        return frame
    return cv2.rotate(frame, ROT_CODES[k])


def parse_color(s: str):
    """'#RRGGBB' or 'B,G,R' -> BGR tuple."""
    s = s.strip()
    if s.startswith("#") and len(s) == 7:
        r, g, b = int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)
        return (b, g, r)
    parts = [x.strip() for x in s.split(",")]
    if len(parts) == 3:
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    raise ValueError(f"bad color: {s!r} (use '#RRGGBB' or 'B,G,R')")


def fit_to_box(frame, target_w: int, target_h: int, mode: str = "letterbox"):
    """Resize `frame` to fit (target_w, target_h). letterbox pads (black);
    crop scales-to-fill then center-crops to kill the overflow."""
    h, w = frame.shape[:2]
    if w == target_w and h == target_h:
        return frame
    if w <= 0 or h <= 0:
        return None
    if mode == "crop":
        scale = max(target_w / w, target_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(frame, (new_w, new_h))
        x0 = (new_w - target_w) // 2
        y0 = (new_h - target_h) // 2
        return resized[y0:y0 + target_h, x0:x0 + target_w]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame, (new_w, new_h))
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def extract(res):
    """MediaPipe result -> (points (33,3), visibility (33,)) or None."""
    if not res.pose_world_landmarks:
        return None
    lm = res.pose_world_landmarks.landmark
    pts = np.array([[l.x, l.y, l.z] for l in lm], dtype=np.float64)
    vis = np.array([l.visibility for l in lm], dtype=np.float64)
    return pts, vis


def kabsch(a: np.ndarray, b: np.ndarray):
    """Best rigid transform so that R @ a + t ~= b (a, b are Nx3)."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    h = (a - ca).T @ (b - cb)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, cb - r @ ca


def avg_rotation(rs: list[np.ndarray]) -> np.ndarray:
    """Average rotation matrices: sum, then project back onto SO(3)."""
    u, _, vt = np.linalg.svd(np.sum(rs, axis=0))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt


def common_mask(ref_vis: np.ndarray, vis: np.ndarray) -> np.ndarray:
    return (ref_vis[KEY] > VIS_MIN) & (vis[KEY] > VIS_MIN)


def send_camera_loop(client: SimpleUDPClient, args: argparse.Namespace, active_ids: list[int], send_head: bool) -> None:
    cam_specs = _parse_cams(args)
    if not cam_specs:
        raise RuntimeError("No cameras specified via --cam/--cams")
    spec_rots = _parse_rots(args.rot, len(cam_specs))

    caps: list[cv2.VideoCapture] = []
    poses: list = []
    opened_specs: list = []
    rot_list: list[int] = []
    native_sizes: list[tuple[int, int]] = []
    for i, spec in enumerate(cam_specs):
        cap = cv2.VideoCapture(spec)
        if not cap.isOpened():
            print(f"[warn] camera {spec} failed to open; skipping", file=sys.stderr)
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        rot = spec_rots[i]
        probe = None
        for _ in range(5):
            ok, f = cap.read()
            if ok and f is not None:
                probe = apply_rot(f, rot)
        if probe is not None:
            native_sizes.append(probe.shape[:2])
        caps.append(cap)
        opened_specs.append(spec)
        rot_list.append(rot)
        poses.append(mp.solutions.pose.Pose(
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ))
    if not caps:
        raise RuntimeError("Could not open any cameras")

    if any(rot_list):
        print("[rot] " + ", ".join(f"cam {k + 1}: {r * 90} deg" for k, r in enumerate(rot_list)))

    border_bgr = parse_color(args.border_color)
    match_w = match_h = None
    if args.auto_match and native_sizes:
        match_h = max(s[0] for s in native_sizes)
        match_w = max(s[1] for s in native_sizes)
        if args.preview_width and match_w > args.preview_width:
            scale = args.preview_width / match_w
            match_w = args.preview_width
            match_h = max(1, int(match_h * scale))
        print(f"[auto-match] target {match_w}x{match_h} via {args.auto_match_mode} "
              f"({len(native_sizes)} cams probed)")
    resize_target_w = args.preview_width if args.preview_width else 960

    L = mp.solutions.pose.PoseLandmark
    prev: dict[str, list[float]] = {}
    hip_offset_y = args.height * 0.53
    n = len(caps)

    # Per-camera transform into camera 1's world frame: p1 = R_k @ p_k + t_k
    R_list = [np.eye(3) for _ in range(n)]
    t_list = [np.zeros(3) for _ in range(n)]
    state = {"syncing": n > 1 and args.sync_frames > 0, "samples": []}

    def smooth(k: str, v: list[float]) -> list[float]:
        o = prev.get(k)
        if o is not None:
            v = [o[i] * args.smooth + v[i] * (1.0 - args.smooth) for i in range(3)]
        prev[k] = v
        return v

    def reset_sync() -> None:
        for k in range(n):
            R_list[k] = np.eye(3)
            t_list[k] = np.zeros(3)
        state["samples"] = []
        state["syncing"] = True
        print(f"[sync] stand still, fully visible to all {n} cameras...")

    def enough_common(results) -> bool:
        ref_vis = results[0][1]
        for k in range(1, n):
            if int(common_mask(ref_vis, results[k][1]).sum()) < MIN_COMMON:
                return False
        return True

    def finish_sync(samples) -> None:
        for k in range(1, n):
            rs, ts = [], []
            for s in samples:
                p0, v0 = s[0]
                pk, vk = s[k]
                m = common_mask(v0, vk)
                r, t = kabsch(pk[KEY][m], p0[KEY][m])
                rs.append(r)
                ts.append(t)
            R_list[k] = avg_rotation(rs)
            t_list[k] = np.mean(ts, axis=0)

            errs = []
            for s in samples:
                p0, v0 = s[0]
                pk, vk = s[k]
                m = common_mask(v0, vk)
                moved = pk[KEY][m] @ R_list[k].T + t_list[k]
                errs.append(np.linalg.norm(moved - p0[KEY][m], axis=1).mean())
            cm = float(np.mean(errs)) * 100.0
            note = "" if cm < 15.0 else "  (high - check camera views / lighting, press 'c' to redo)"
            print(f"[sync] cam {k + 1} aligned to cam 1, residual {cm:.1f} cm{note}")

    def merge(results):
        """Visibility-weighted average of all cams' landmarks in cam 1's frame."""
        acc = np.zeros((33, 3))
        wsum = np.zeros(33)
        got = False
        for k, r in enumerate(results):
            if r is None:
                continue
            got = True
            pts, vis = r
            p = pts @ R_list[k].T + t_list[k]
            w = np.maximum(vis, 0.05)
            acc += p * w[:, None]
            wsum += w
        if not got:
            return None
        return acc / wsum[:, None]

    def body_frame(pts):
        hip = (pts[L.LEFT_HIP] + pts[L.RIGHT_HIP]) * 0.5
        sh = (pts[L.LEFT_SHOULDER] + pts[L.RIGHT_SHOULDER]) * 0.5
        up = sh - hip
        nrm = np.linalg.norm(up)
        if nrm < 1e-6:
            return None
        up = up / nrm
        right = pts[L.RIGHT_SHOULDER] - pts[L.LEFT_SHOULDER]
        right = right - np.dot(right, up) * up
        nrm = np.linalg.norm(right)
        if nrm < 1e-6:
            return None
        right = right / nrm
        forward = np.cross(up, right)
        return right, up, forward, hip

    def to_local(p, fr) -> np.ndarray:
        right, up, forward, hip = fr
        d = np.asarray(p, dtype=np.float64) - hip
        return np.array([np.dot(d, right), np.dot(d, up), np.dot(d, forward)])

    def landmark_world(pts, idx):
        if idx == 1:
            return (pts[L.LEFT_HIP] + pts[L.RIGHT_HIP]) * 0.5
        if idx == 2:
            return pts[L.LEFT_ANKLE]
        if idx == 3:
            return pts[L.RIGHT_ANKLE]
        if idx == 4:
            hip = (pts[L.LEFT_HIP] + pts[L.RIGHT_HIP]) * 0.5
            sh = (pts[L.LEFT_SHOULDER] + pts[L.RIGHT_SHOULDER]) * 0.5
            return hip + 0.65 * (sh - hip)
        if idx == 5:
            return pts[L.LEFT_KNEE]
        if idx == 6:
            return pts[L.RIGHT_KNEE]
        if idx == 7:
            return pts[L.LEFT_ELBOW]
        if idx == 8:
            return pts[L.RIGHT_ELBOW]
        return None

    def head_world(pts):
        return (pts[L.LEFT_EAR] + pts[L.RIGHT_EAR]) * 0.5

    def cam_yaw(pts) -> float:
        dx = pts[L.RIGHT_SHOULDER][0] - pts[L.LEFT_SHOULDER][0]
        dz = -(pts[L.RIGHT_SHOULDER][2] - pts[L.LEFT_SHOULDER][2])
        return math.degrees(math.atan2(-dz, max(abs(dx), 1e-4)))

    def build_preview(frames_res, target_w, border, border_color, mw, mh, mode):
        strips = []
        for frame, res in frames_res:
            if frame is None:
                continue
            disp = frame.copy()
            if res is not None and res.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    disp, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS
                )
            if mw and mh:
                disp = fit_to_box(disp, mw, mh, mode)
                if disp is None:
                    continue
            else:
                h, w = disp.shape[:2]
                if w <= 0 or h <= 0:
                    continue
                new_h = max(1, int(h * target_w / w))
                disp = cv2.resize(disp, (target_w, new_h))
            if border > 0:
                disp = cv2.copyMakeBorder(
                    disp, border, border, border, border,
                    cv2.BORDER_CONSTANT, value=border_color,
                )
            strips.append(disp)
        if not strips:
            return None
        return cv2.vconcat(strips)

    labels = ",".join(str(s) for s in opened_specs)
    print(f"[CAM OSC] {n} camera(s) [{labels}], {len(active_ids)} trackers"
          f"{' + head' if send_head else ''} -> {args.ip}:{args.port}"
          f"  (press 'q' to quit{', c to re-sync cams' if n > 1 else ''})")
    if state["syncing"]:
        print(f"[sync] stand still, fully visible to all {n} cameras "
              f"({args.sync_frames} frames)...")

    try:
        while True:
            results: list = []
            frames_res: list[tuple] = []
            any_frame = False

            for cap, pose, rot in zip(caps, poses, rot_list):
                ok, frame = cap.read()
                if not ok:
                    results.append(None)
                    continue
                any_frame = True
                frame = apply_rot(frame, rot)
                frame = cv2.flip(frame, 1)
                res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frames_res.append((frame, res))
                results.append(extract(res))

            if not any_frame:
                break

            status = ""
            if state["syncing"]:
                if all(r is not None for r in results) and enough_common(results):
                    state["samples"].append(results)
                status = f"syncing cams {len(state['samples'])}/{args.sync_frames} - stand still"
                if len(state["samples"]) >= args.sync_frames:
                    finish_sync(state["samples"])
                    state["syncing"] = False
                    state["samples"] = []
                    status = ""
            else:
                pts = merge(results)
                if pts is not None:
                    fr = body_frame(pts)
                    if fr is not None:
                        yaw = cam_yaw(pts)
                        trackers = {}
                        for idx in active_ids:
                            p = landmark_world(pts, idx)
                            if p is None:
                                continue
                            loc = to_local(p, fr)
                            vrc = [float(loc[0]), float(loc[1]) + hip_offset_y, float(loc[2])]
                            trackers[idx] = (smooth(f"t{idx}", vrc), [0.0, yaw, 0.0])
                        head = None
                        if send_head:
                            loc = to_local(head_world(pts), fr)
                            vrc = [float(loc[0]), float(loc[1]) + hip_offset_y, float(loc[2])]
                            head = (smooth("head", vrc), [0.0, yaw, 0.0])
                        send_frame(client, trackers, head, active_ids)

            if not args.no_preview:
                img = build_preview(frames_res, resize_target_w, args.border,
                                    border_bgr, match_w, match_h, args.auto_match_mode)
                if img is not None:
                    if status:
                        cv2.putText(img, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8, (0, 255, 255), 2)
                    cv2.imshow("vrc-fbt", img)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("c") and n > 1:
                        reset_sync()
    finally:
        for cap in caps:
            cap.release()
        for p in poses:
            p.close()
        cv2.destroyAllWindows()


def main() -> None:
    args = build_parser().parse_args()
    client = SimpleUDPClient(args.ip, args.port)
    active_ids = POINT_PRESETS[args.points]
    send_head = not args.no_head
    try:
        if args.fake:
            send_fake_loop(client, args.height, args.fps, active_ids, send_head)
        else:
            send_camera_loop(client, args, active_ids, send_head)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
PYEOF
}

write_launcher() {
  cat > "$BIN/fbt" <<'SHEOF'
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_SELF="$HOME/.local/share/vrc-fbt/self-installer.sh"
APP="$HOME/.local/share/vrc-fbt"
CFG="$HOME/.config/vrc-fbt/ip"

resolve_ip() {
  local explicit_ip="${1:-}"
  if [ -n "$explicit_ip" ]; then
    printf '%s' "$explicit_ip" > "$CFG"
    printf '%s' "$explicit_ip"
    return 0
  fi
  if [ -f "$CFG" ] && [ -s "$CFG" ]; then
    cat "$CFG"
    return 0
  fi
  read -rp "Quest IP (Quick Settings > Wi-Fi > network > scroll down): " new_ip
  printf '%s' "$new_ip" > "$CFG"
  printf '%s' "$new_ip"
}

cmd="${1:-run}"
case "$cmd" in
  install|update)
    if [ ! -f "$SCRIPT_SELF" ]; then
      echo "Installer bundle missing at $SCRIPT_SELF. Re-run the original bootstrap script once." >&2
      exit 1
    fi
    bash "$SCRIPT_SELF" "$cmd"
    ;;
  fake)
    shift
    maybe_ip=""
    if [ "${1:-}" != "" ] && [[ "${1:-}" != -* ]]; then
      maybe_ip="$1"; shift
    fi
    IP="$(resolve_ip "$maybe_ip")"
    exec "$APP/venv/bin/python" "$APP/fbt.py" "$IP" --fake "$@"
    ;;
  cam)
    shift
    maybe_ip=""
    if [ "${1:-}" != "" ] && [[ "${1:-}" != -* ]]; then
      maybe_ip="$1"; shift
    fi
    IP="$(resolve_ip "$maybe_ip")"
    exec "$APP/venv/bin/python" "$APP/fbt.py" "$IP" "$@"
    ;;
  *)
    maybe_ip=""
    if [ "${1:-}" != "" ] && [[ "${1:-}" != -* ]]; then
      maybe_ip="$1"; shift
    fi
    IP="$(resolve_ip "$maybe_ip")"
    exec "$APP/venv/bin/python" "$APP/fbt.py" "$IP" "$@"
    ;;
esac
SHEOF
  chmod +x "$BIN/fbt"
  ln -sf "$BIN/fbt" "$BIN/vrc-fbt"
}

write_desktop_entry() {
  cat > "$DESKTOP_DIR/vrc-fbt.desktop" <<DEOF
[Desktop Entry]
Name=VRC FBT (8-Point Fake OSC)
Comment=Stream 8-point + head test OSC tracker data to VRChat
Exec=$BIN/fbt fake
Terminal=true
Type=Application
Categories=Utility;
DEOF
}

main() {
  local action="${1:-install}"
  if [ "$(readlink -f "$0")" != "$(readlink -f "$APP/self-installer.sh")" ]; then
    cp -f "$0" "$APP/self-installer.sh"
  fi
  chmod +x "$APP/self-installer.sh"

  setup_venv
  write_tracker_script
  write_launcher
  write_desktop_entry
  install_or_update_slimevr "$action"

  echo
  echo "Done ($action)."
  echo "  Stream 8-point + head fake OSC:  fbt fake [QUEST_IP] [--height 1.70] [--points 8]"
  echo "  Stream cam OSC single camera:    fbt cam [QUEST_IP] --cam 0 [--rot 1]"
  echo "  Stream cam OSC multi-cam merge:  fbt cam [QUEST_IP] --cams 0,1,2 [--rot 2,4,1] [--sync-frames 10]"
  echo "  --rot per cam: 1=90 cw, 2=180, 3=270, 4=none (same order as the cams)"
  echo "  Multi-cam: stand still in view of all cams at start; press 'c' in the preview to re-sync"
  echo "  Launch SlimeVR Server:           slimevr-server"
  echo "  Update SlimeVR & script:         fbt update"
}

main "${1:-install}"
