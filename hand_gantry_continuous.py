"""CoreXY hand control with a calibrated, fixed control rectangle.
Install: python3 -m pip install opencv-python mediapipe pyserial numpy
Place gesture_recognizer.task beside this file.
C: calibrate; open palm: auto-enable/resume; E: release manual pause; D: pause; Q: stop and quit.
Exiting stops the gantry in place; Arduino servo angles are unchanged.
Start the physical carriage at START_X_MM, START_Y_MM before connecting.
REQUIRES CoreXY_Continuous.ino at 115200 baud (old firmware is incompatible).
Streams absolute targets at 10 Hz; Arduino handles acceleration and pulse timing.
Positions are commanded-step estimates, not encoder feedback. No homing is added.
"""
import math
import time
from pathlib import Path
from collections import deque
import cv2
import mediapipe as mp

import serial
from serial.tools import list_ports
import numpy as np

arduino = None
arduino_status = "Arduino: not detected"


def find_arduino_port(ports):
    mac_ports = [port for port in ports if port.device.startswith("/dev/cu.")]
    candidates = mac_ports or list(ports)
    arduino_ports = []

    for port in candidates:
        description = " ".join(
            value or ""
            for value in (port.description, port.manufacturer, port.product)
        ).lower()
        if port.vid in (0x2341, 0x2A03) or "arduino" in description:
            arduino_ports.append(port)

    if len(arduino_ports) == 1:
        return arduino_ports[0]
    if arduino_ports:
        return None

    usb_serial_markers = (
        "usbmodem",
        "usbserial",
        "wchusbserial",
        "slab_usbtouart",
        "usbtouart",
    )
    usb_serial_ports = [
        port for port in candidates
        if any(marker in port.device.lower() for marker in usb_serial_markers)
    ]
    return usb_serial_ports[0] if len(usb_serial_ports) == 1 else None


serial_ports = list(list_ports.comports())
arduino_port = find_arduino_port(serial_ports)
if arduino_port is None:
    available_ports = ", ".join(port.device for port in serial_ports) or "none"
    print(f"Arduino not detected. Available serial ports: {available_ports}")
else:
    try:
        arduino = serial.Serial(
            arduino_port.device,
            115200,
            timeout=0,
            write_timeout=0.12,
        )

        # Opening the port usually resets the Uno.
        time.sleep(2)
        arduino.reset_input_buffer()
    except serial.SerialException as exc:
        if arduino is not None and arduino.is_open:
            arduino.close()
        arduino = None
        arduino_status = "Arduino: found but connection failed"
        print(f"Could not connect to Arduino on {arduino_port.device}: {exc}")
    else:
        arduino_status = f"Arduino: connected ({arduino_port.device})"
        print(arduino_status)

busy = False
serial_buffer = ""
motion_enabled = False
manual_pause = False  # D pauses until E or a successful recalibration
position_known = True  # Manual starting-position assumption; see file header.
position_received = False
move_sent_time = 0.0
control_status = "Press C to calibrate, then open your palm"


# --- Gantry settings ---
BED_X_MM = 1500.0            # usable travel in X
BED_Y_MM = 1500.0            # usable travel in Y
START_X_MM = BED_X_MM / 2   # where the gantry physically is when the
START_Y_MM = BED_Y_MM / 2   # script starts (default: the middle)

# --- Hand-size ruler settings ---
REACH_X = 4.0               # hand units from the bed centre to its left/right edge
REACH_Y = 3.0               # hand units from the bed centre to its top/bottom edge
TARGET_SMOOTHING = 0.3      # 0-1: lower = smoother but slower to react
HAND_DEADBAND_PX = 12.0     # Ignore shaking within this radius of last accepted point
accepted_hand_position = None

# --- Motion settings ---
# No small-move splitting: continuous Arduino firmware follows absolute targets.

MM_PER_HAND_X = BED_X_MM / (2 * REACH_X)
MM_PER_HAND_Y = BED_Y_MM / (2 * REACH_Y)

# Gantry state, tracked in Python because the Arduino takes relative moves.
gantry_x, gantry_y = START_X_MM, START_Y_MM   # position after finished moves
target_x, target_y = START_X_MM, START_Y_MM   # where the hand wants it

# Ruler state.
anchor = None       # [x, y] pixel position that maps to `origin`
origin = None       # (x, y) gantry position in mm that the anchor maps to
ruler = None        # smoothed hand size in pixels
last_hand_time = 0.0
# --- Snake (gantry trail) settings ---
SNAKE_LENGTH = 60         # how many past positions the snake keeps
SNAKE_MIN_MOVE_MM = 1.0   # add a new segment only after moving this far
MAP_WIDTH = 200           # mini-map width in pixels
MAP_MARGIN = 20           # gap between the mini-map and the frame edge

snake = deque(maxlen=SNAKE_LENGTH)
last_servo_command = None
candidate_command = None
candidate_since = time.monotonic()
GESTURE_HOLD_SECONDS = 0.15

MODEL_PATH = Path(__file__).with_name("gesture_recognizer.task")

options = mp.tasks.vision.GestureRecognizerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
)


def accept_hand_position(px, py, previous, threshold):
    """Ignore small displacement; slow deliberate movement still accumulates."""
    if previous is None or math.hypot(px-previous[0], py-previous[1]) >= threshold:
        return (px, py)
    return previous


# Open palm detection code block
# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
def joint_angle(a, b, c):
    """Angle at landmark b, in degrees."""
    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator < 1e-8:
        return 0.0

    cosine = np.dot(ba, bc) / denominator
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def is_open_hand(landmarks, width, height):
    # Use image pixel proportions so x/y have the same scale.
    points = np.array([
        [point.x * width, point.y * height]
        for point in landmarks
    ])

    # MCP, PIP, DIP, TIP for the four fingers.
    fingers = [
        (5, 6, 7, 8),      # Index
        (9, 10, 11, 12),   # Middle
        (13, 14, 15, 16),  # Ring
        (17, 18, 19, 20),  # Pinky
    ]

    for mcp, pip, dip, tip in fingers:
        pip_angle = joint_angle(
            points[mcp], points[pip], points[dip]
        )
        dip_angle = joint_angle(
            points[pip], points[dip], points[tip]
        )

        if pip_angle < 155 or dip_angle < 150:
            return False

    return True

def is_closed_fist(landmarks, width, height):
    points = np.array([
        [point.x * width, point.y * height]
        for point in landmarks
    ])

    fingers = [
        (5, 6, 7, 8),      # Index
        (9, 10, 11, 12),   # Middle
        (13, 14, 15, 16),  # Ring
        (17, 18, 19, 20),  # Pinky
    ]

    for mcp, pip, dip, tip in fingers:
        angle = joint_angle(
            points[mcp], points[pip], points[dip]
        )

        # A curled finger should have a bent PIP joint,
        # with its tip closer to the knuckle than its DIP joint.
        tip_distance = np.linalg.norm(points[tip] - points[mcp])
        dip_distance = np.linalg.norm(points[dip] - points[mcp])

        if angle > 120 or tip_distance >= dip_distance:
            return False

    return True
# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!


# Continuous firmware protocol: T x y (absolute mm), S, H, L, Q.
# Status: POS x y servo_open active fault; CFG width height steps_per_mm.
SEND_PERIOD = 0.10
STATUS_TIMEOUT = 1.5
last_send = 0.0
last_status = 0.0
streaming = False
firmware_active = False
firmware_fault = False
configuration_ok = False


def read_status():
    global serial_buffer, gantry_x, gantry_y, position_known, last_status
    global firmware_active, firmware_fault, configuration_ok
    if arduino is None:
        return
    if arduino.in_waiting:
        serial_buffer += arduino.read(arduino.in_waiting).decode(errors="ignore")
    while "\n" in serial_buffer:
        line, serial_buffer = serial_buffer.split("\n", 1)
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "CFG":
            if len(fields) != 4:
                raise RuntimeError("Wrong Arduino protocol; upload continuous firmware")
            bx, by, spm = map(float, fields[1:])
            if abs(bx-BED_X_MM)>0.01 or abs(by-BED_Y_MM)>0.01:
                raise RuntimeError("Python and Arduino workspace dimensions differ")
            if abs(spm-13.5092)>0.001:
                raise RuntimeError("Arduino calibration differs from expected 3.3773")
            configuration_ok = True
        elif fields[0] == "POS":
            if len(fields) != 6:
                raise RuntimeError("Old Arduino protocol; upload continuous firmware")
            x, y = float(fields[1]), float(fields[2])
            if not (math.isfinite(x) and math.isfinite(y)
                    and 0 <= x <= BED_X_MM and 0 <= y <= BED_Y_MM):
                raise RuntimeError("Invalid Arduino position")
            gantry_x, gantry_y = x, y
            firmware_active = fields[4] == "1"
            firmware_fault = fields[5] == "1"
            last_status = time.monotonic()
            position_known = not firmware_fault


def stream_target(x, y):
    arduino.write(f"T {x:.3f} {y:.3f}\n".encode())


def stop_stream():
    global streaming
    if arduino is not None:
        arduino.write(b"S\n")
    streaming = False


# Verify matching firmware and dimensions before enabling control.
position_known = False
if arduino is not None:
    arduino.write(b"S\nL\nQ\n")
    deadline=time.monotonic()+3
    while time.monotonic()<deadline and not (configuration_ok and last_status):
        read_status()
        time.sleep(0.01)
    if not configuration_ok or not position_known:
        arduino.write(b"S\n")
        arduino.close()
        raise RuntimeError("Continuous Arduino firmware did not respond; check upload and 115200 baud")

camera = cv2.VideoCapture(0)

try:
    with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
        previous_timestamp = -1

        while camera.isOpened():
            success, frame = camera.read()
            if not success:
                break

            # Mirror the image for intuitive interaction.
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # VIDEO mode requires increasing timestamps in milliseconds.
            timestamp = max(
                previous_timestamp + 1,
                time.monotonic_ns() // 1_000_000
            )
            previous_timestamp = timestamp


            # Get results from camera
            # !!!
            result = recognizer.recognize_for_video(image, timestamp)
            # !!!

            height, width = frame.shape[:2]

            # Servo motor code block
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            height, width = frame.shape[:2]
            servo_command = None

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                if is_open_hand(hand, width, height):
                    servo_command = "H"

                elif is_closed_fist(hand, width, height):
                    servo_command = "L"

                elif result.gestures and result.gestures[0]:
                    gesture = result.gestures[0][0]

                    if (
                        gesture.score >= 0.6
                        and gesture.category_name in (
                            "Closed_Fist",
                            "Thumb_Up",
                            "Thumb_Down",
                        )
                    ):
                        servo_command = "L"

            # Require a stable gesture before changing the servo target.
            now = time.monotonic()
            if servo_command != candidate_command:
                candidate_command = servo_command
                candidate_since = now

            if (
                candidate_command is not None
                and now - candidate_since >= GESTURE_HOLD_SECONDS
                and candidate_command != last_servo_command
                and arduino is not None
            ):
                arduino.write((candidate_command + "\n").encode())
                last_servo_command = candidate_command
                if candidate_command == "L":
                    motion_enabled = False
                    control_status = "Servo closed: open your palm to resume"
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!



            # Fixed calibrated mapping; no depth/tilt-driven resizing.
            hand_visible = bool(result.hand_landmarks)
            if hand_visible:
                hand = result.hand_landmarks[0]
                palm = hand[9]
                px, py = palm.x * width, palm.y * height
                accepted_hand_position = accept_hand_position(
                    px, py, accepted_hand_position, HAND_DEADBAND_PX
                )
                px, py = accepted_hand_position
                last_hand_time = now
                if anchor is not None:
                    raw_x = origin[0] + (px-anchor[0])/ruler*MM_PER_HAND_X
                    raw_y = origin[1] + (py-anchor[1])/ruler*MM_PER_HAND_Y
                    raw_x = float(np.clip(raw_x, 0, BED_X_MM))
                    raw_y = float(np.clip(raw_y, 0, BED_Y_MM))
                    target_x += TARGET_SMOOTHING * (raw_x-target_x)
                    target_y += TARGET_SMOOTHING * (raw_y-target_y)
            else:
                accepted_hand_position = None
                # Tracking loss pauses motion; a confirmed open palm can resume it.
                if motion_enabled:
                    motion_enabled = False
                    control_status = "Hand lost: paused; show an open palm to resume"

            # Target streaming does NOT wait for a completed movement.
            if arduino is not None:
                read_status()
                if firmware_fault:
                    motion_enabled = False
                    control_status = "Arduino fault: verify position and reset before restarting"
                if now-last_status > STATUS_TIMEOUT:
                    motion_enabled = False
                    position_known = False
                    control_status = "Arduino status lost; movement stopped"
                # Re-arm from a confirmed open palm, without requiring E.
                # Manual pause, missing calibration, and faults still block motion.
                auto_enable = (
                    not manual_pause and anchor is not None
                    and position_known and hand_visible and not firmware_fault
                    and now-last_status <= STATUS_TIMEOUT
                    and candidate_command == "H"
                    and now-candidate_since >= GESTURE_HOLD_SECONDS
                    and last_servo_command == "H"
                )
                if auto_enable and not motion_enabled:
                    motion_enabled = True
                    control_status = "Enabled by open palm"

                permitted = (motion_enabled and position_known and hand_visible
                             and anchor is not None and last_servo_command == "H"
                             and servo_command == "H" and not firmware_fault)
                if permitted:
                    if now-last_send >= SEND_PERIOD:





                        # Small inset prevents edge rounding from requesting out-of-bed pulses.
                        EDGE_MARGIN_MM = 160





                        stream_target(
                            float(np.clip(
                                target_x, EDGE_MARGIN_MM,
                                BED_X_MM - EDGE_MARGIN_MM
                            )),
                            float(np.clip(
                                target_y, EDGE_MARGIN_MM,
                                BED_Y_MM - EDGE_MARGIN_MM
                            ))
                        )
                        last_send = now
                        streaming = True
                elif streaming:
                    stop_stream()
                busy = firmware_active

            label = "No hand"

            if result.hand_landmarks:
                label = "Unknown gesture"

                # Draw the detected hand landmarks.
                height, width = frame.shape[:2]
                for landmark in result.hand_landmarks[0]:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

                if result.gestures and result.gestures[0]:
                    gesture = result.gestures[0][0]

                    # Display gesture name if confidence > 60%
                    if gesture.score >= 0.6:
                        label = (
                            f"{gesture.category_name} "
                            f"({gesture.score:.0%})"
                        )

                hand = result.hand_landmarks[0]

            # Draw the area of the image that currently maps to the bed.
            if anchor is not None:
                left = anchor[0] - origin[0] / MM_PER_HAND_X * ruler
                right = anchor[0] + (BED_X_MM - origin[0]) / MM_PER_HAND_X * ruler
                top = anchor[1] - origin[1] / MM_PER_HAND_Y * ruler
                bottom = anchor[1] + (BED_Y_MM - origin[1]) / MM_PER_HAND_Y * ruler
                cv2.rectangle(
                    frame,
                    (int(left), int(top)),
                    (int(right), int(bottom)),
                    (255, 200, 0), 2
                )

            cv2.putText(
                frame, label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 125, 255), 2
            )

            cv2.putText(
                frame,
                f"Target: {target_x:.0f}, {target_y:.0f} mm",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 200, 0), 2
            )

            status_color = (0, 255, 0) if arduino is not None else (0, 125, 255)
            cv2.putText(
                frame,
                arduino_status,
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                status_color,
                2,
            )

            # Snake code block: trail of the gantry on a mini-map of the bed
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            if arduino is not None:
                snake_x, snake_y = gantry_x, gantry_y
            else:
                # No Arduino: follow the target so it can be previewed.
                snake_x, snake_y = target_x, target_y

            if (
                not snake
                or math.hypot(snake_x - snake[-1][0], snake_y - snake[-1][1])
                >= SNAKE_MIN_MOVE_MM
            ):
                snake.append((snake_x, snake_y))

            map_height = int(MAP_WIDTH * BED_Y_MM / BED_X_MM)
            map_left = width - MAP_WIDTH - MAP_MARGIN
            map_top = MAP_MARGIN

            # Darken the mini-map area and outline the bed.
            frame[map_top:map_top + map_height,
                  map_left:map_left + MAP_WIDTH] //= 3
            cv2.rectangle(
                frame,
                (map_left, map_top),
                (map_left + MAP_WIDTH, map_top + map_height),
                (255, 255, 255), 1
            )

            # Convert bed millimetres to mini-map pixels (physical +Y points down).
            points = [
                (
                    int(map_left + x / BED_X_MM * MAP_WIDTH),
                    int(map_top + (y / BED_Y_MM) * map_height),
                )
                for x, y in list(snake) + [(snake_x, snake_y)]
            ]

            # Body: thin at the tail, thick at the head.
            for i in range(1, len(points)):
                thickness = 1 + int(6 * i / len(points))
                cv2.line(frame, points[i - 1], points[i], (0, 200, 0), thickness)

            # Head: the gantry's current position.
            cv2.circle(frame, points[-1], 6, (0, 255, 0), -1)

            # Cross: where the hand is asking the gantry to go.
            cv2.drawMarker(
                frame,
                (
                    int(map_left + target_x / BED_X_MM * MAP_WIDTH),
                    int(map_top + (target_y / BED_Y_MM) * map_height),
                ),
                (0, 0, 255), cv2.MARKER_CROSS, 10, 2
            )
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            cv2.putText(frame, control_status, (20, height - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 1)
            cv2.putText(frame, "C: calibrate | Open palm: run | D: pause | E: resume | Q: quit",
                        (20, height - 75), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 1)
            cv2.imshow("CoreXY hand control", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("d"):
                manual_pause = True
                motion_enabled = False
                control_status = "Manually paused: press E or recalibrate with C"
            elif key == ord("c"):
                manual_pause = True
                motion_enabled = False
                if busy:
                    control_status = "Wait for current move, then press C again"
                elif not position_known:
                    control_status = "Position unknown: check physical reference and restart"
                elif not hand_visible:
                    control_status = "Show your hand, then press C"
                else:
                    wrist, palm = hand[0], hand[9]
                    px, py = palm.x * width, palm.y * height
                    size = math.hypot(px-wrist.x*width, py-wrist.y*height)
                    margin = 30
                    if size <= 10 or width <= 2*margin or height <= 2*margin:
                        control_status = "Show palm facing camera, then press C"
                    else:
                        ruler = min(size, (width-2*margin)/(2*REACH_X),
                                    (height-2*margin)/(2*REACH_Y))
                        origin = (gantry_x, gantry_y)
                        left_extent = origin[0]/MM_PER_HAND_X*ruler
                        right_extent = (BED_X_MM-origin[0])/MM_PER_HAND_X*ruler
                        top_extent = origin[1]/MM_PER_HAND_Y*ruler
                        bottom_extent = (BED_Y_MM-origin[1])/MM_PER_HAND_Y*ruler
                        anchor = [float(np.clip(px, margin+left_extent,
                                                width-margin-right_extent)),
                                  float(np.clip(py, margin+top_extent,
                                                height-margin-bottom_extent))]
                        accepted_hand_position = (px, py)
                        target_x, target_y = gantry_x, gantry_y
                        manual_pause = False
                        candidate_since = now  # Require a fresh stable hold after calibration.
                        control_status = "Calibrated: open your palm to enable"
            elif key == ord("e"):
                if (not busy and position_known and anchor is not None
                    and hand_visible and last_servo_command == "H"
                    and servo_command == "H"):
                    manual_pause = False
                    candidate_since = now
                    control_status = "Manual pause released: hold your palm open"
                else:
                    control_status = "Need calibration, known idle position, and open palm"

finally:
    try:
        # Stop in place on exit; never command an automatic return.
        if arduino is not None and arduino.is_open:
            arduino.write(b"S\n")
            arduino.flush()
    finally:
        if arduino is not None:
            arduino.close()
        camera.release()
        cv2.destroyAllWindows()