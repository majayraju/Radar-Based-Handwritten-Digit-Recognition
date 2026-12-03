# capture_digit_data.py
# Collects 3-second Sparse IQ radar captures for in-air handwritten digit recognition.
# Requires: acconeer-exptool  (pip install acconeer-exptool)

import io
import time
import wave
import pathlib
import threading
import numpy as np
from acconeer.exptool import a121

try:
    import winsound  # Windows only - used for the soft start/end beeps
except ImportError:
    winsound = None

# ---------------- SETTINGS (tweak these) ----------------
COM_PORT = None            # None = auto-detect the sensor's port. Set e.g. "COM5" to force a specific port.
SENSOR_ID = 1
CAPTURE_SECONDS = 3.0
NUM_FRAMES = 70                                   # frames per capture -> saved shape (70, 105)
FRAME_RATE = NUM_FRAMES / CAPTURE_SECONDS         # ~23.3 Hz so 3 s gives exactly 70 frames

# 1 sweep per frame keeps each frame small (~480 bytes). The serial link (115200 baud)
# can only carry ~11.5 KB/s, so 16 sweeps/frame limited us to ~1.5 frames/s.
SWEEPS_PER_FRAME = 1
HWAAS = 16                 # on-sensor averaging per point (keeps the signal clean with 1 sweep)

START_POINT = 40          # ~0.1 m from sensor (approx, in 2.5mm units)
NUM_POINTS = 120           # ~0.1m to ~0.4m range, as sampled by the sensor
STEP_LENGTH = 1            # 1 = finest resolution (~2.5mm steps)

# The first several range bins sit very close to the sensor and pick up
# near-field TX/RX antenna leakage rather than real reflections - this shows
# up as a strong, constant bright band at close range even with nothing in
# front of the sensor. We crop those bins out after capture so saved samples
# only contain the usable range. Effective saved range becomes:
#   (START_POINT + CROP_NEAR_BINS * STEP_LENGTH) * 2.5mm  to  ~0.4m
#   i.e. roughly 13.75cm to 40cm with the defaults below.
CROP_NEAR_BINS = 15
SAVED_NUM_POINTS = NUM_POINTS - CROP_NEAR_BINS   # 105 - shape saved to disk

# Beeps: low pitch and quiet. winsound.Beep() has no volume control, so we
# synthesize a soft sine tone in memory instead (volume 0.0 - 1.0).
BEEP_VOLUME = 0.12
BEEP_START_HZ, BEEP_START_MS = 520, 150    # recording starts
BEEP_END_HZ, BEEP_END_MS = 380, 220        # recording ends (slightly lower)

DATASET_DIR = pathlib.Path("dataset")
# ----------------------------------------------------------


def _make_tone(freq_hz, duration_ms, volume, sample_rate=22050):
    """Builds a small mono WAV (as bytes) containing a soft sine tone."""
    n = int(sample_rate * duration_ms / 1000)
    t = np.arange(n) / sample_rate
    envelope = np.ones(n)
    fade = max(1, int(sample_rate * 0.01))          # 10 ms fade in/out to avoid clicks
    envelope[:fade] = np.linspace(0, 1, fade)
    envelope[-fade:] = np.linspace(1, 0, fade)
    samples = np.sin(2 * np.pi * freq_hz * t) * envelope * volume * 32767
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


_TONE_START = _make_tone(BEEP_START_HZ, BEEP_START_MS, BEEP_VOLUME)
_TONE_END = _make_tone(BEEP_END_HZ, BEEP_END_MS, BEEP_VOLUME)


def _play(tone):
    if winsound is None:
        return
    # SND_MEMORY can't be combined with SND_ASYNC, so play it from a tiny
    # background thread - this keeps the radar read loop from being delayed.
    threading.Thread(
        target=lambda: winsound.PlaySound(tone, winsound.SND_MEMORY), daemon=True
    ).start()


def beep_start():
    _play(_TONE_START)


def beep_end():
    _play(_TONE_END)


def build_session_config():
    sensor_config = a121.SensorConfig(
        sweeps_per_frame=SWEEPS_PER_FRAME,
        hwaas=HWAAS,
        frame_rate=FRAME_RATE,
        start_point=START_POINT,
        num_points=NUM_POINTS,
        step_length=STEP_LENGTH,
    )
    return a121.SessionConfig({SENSOR_ID: sensor_config})


def connect_sensor():
    if COM_PORT:
        print(f"Connecting to sensor on {COM_PORT} ...")
        client = a121.Client.open(serial_port=COM_PORT)
    else:
        print("Auto-detecting sensor port ...")
        client = a121.Client.open(serial_port="COM5", override_baudrate=115200)
        print(client.server_info)
    time.sleep(1.0)  # let the connection settle before sending further commands
    print("Connected.")
    return client


def countdown():
    for n in ["3", "2", "1", "GO!"]:
        print(n)
        time.sleep(0.7)


def capture_one_sample(client, on_start=None, on_end=None):
    """Sets up a fresh session and records NUM_FRAMES frames, returned as a 2D array
    (frames x saved range points), with the near-field leakage bins already cropped out.

    on_start / on_end are optional callbacks fired right when the radar actually
    begins recording and right after it stops (used for the beeps and the timer)."""
    # Re-run setup right before starting, so there's no long idle gap that can
    # cause the sensor connection to go stale.
    client.setup_session(build_session_config())
    client.start_session()

    if on_start:
        on_start()

    frames = []
    try:
        for _ in range(NUM_FRAMES):
            result = client.get_next()
            frame = result.frame  # shape: (sweeps_per_frame, num_points), complex IQ
            # Collapse sweeps in the frame to one range profile (mean amplitude across sweeps)
            amplitude_profile = np.abs(frame).mean(axis=0)
            # Crop out the near-field leakage bins before saving.
            amplitude_profile = amplitude_profile[CROP_NEAR_BINS:]
            frames.append(amplitude_profile)
    finally:
        if on_end:
            on_end()

    client.stop_session()

    data_2d = np.stack(frames, axis=0)  # shape: (NUM_FRAMES, SAVED_NUM_POINTS) -> your range-time map
    return data_2d


def save_sample(data_2d, digit, sample_index):
    digit_dir = DATASET_DIR / str(digit)
    digit_dir.mkdir(parents=True, exist_ok=True)
    filename = digit_dir / f"digit_{digit}_{sample_index:03d}.npy"
    np.save(filename, data_2d)
    print(f"Saved: {filename}  shape={data_2d.shape}")


def next_sample_index(digit):
    digit_dir = DATASET_DIR / str(digit)
    if not digit_dir.exists():
        return 1
    existing = list(digit_dir.glob(f"digit_{digit}_*.npy"))
    return len(existing) + 1


def main():
    client = connect_sensor()

    print("\nReady. Type a digit (0-9) and press Enter to record a sample.")
    print("Type 'q' to quit.\n")

    try:
        while True:
            digit = input("Digit to record (0-9, or q to quit): ").strip()
            if digit.lower() == "q":
                break
            if digit not in [str(i) for i in range(10)]:
                print("Please enter a single digit 0-9.")
                continue

            countdown()
            try:
                data_2d = capture_one_sample(client, on_start=beep_start, on_end=beep_end)
            except Exception as e:
                print(f"\nCapture failed: {e}")
                print("Reconnecting to sensor...")
                try:
                    client.close()
                except Exception:
                    pass
                client = connect_sensor()
                print("Reconnected. Try that digit again.\n")
                continue

            idx = next_sample_index(digit)
            save_sample(data_2d, digit, idx)
            print()

    finally:
        client.close()
        print("Sensor disconnected. Done.")


if __name__ == "__main__":
    main()
