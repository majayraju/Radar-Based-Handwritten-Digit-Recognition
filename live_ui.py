# live_ui.py
# Live UI for the radar in-air digit recognition project.
#
# Features:
#   - Start button: runs a 3-2-1-GO countdown, then captures a 3-second sample
#     from the radar (reusing capture_digit_data.py's connection/capture code).
#     A low, soft beep marks the start and end of recording, and an on-screen
#     timer counts down the 3 seconds.
#   - Displays the captured sample as a 2D range-time map.
#   - Shows the CNN's predicted digit (if a trained model exists yet).
#   - Save & Retrain button: saves the captured sample under the digit you
#     specify, then re-runs preprocessing and training on the full updated
#     dataset, and reloads the freshly trained model.
#
# Run this from the same folder as capture_digit_data.py, preprocess_dataset.py
# and train_cnn.py - it imports functions directly from those files.
#
# Requires: matplotlib, tensorflow (already installed), plus everything
# capture_digit_data.py / preprocess_dataset.py / train_cnn.py need.

import time
import threading
import queue
import pathlib

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import tensorflow as tf

# Reuse the already-written, already-tested pipeline code directly.
import capture_digit_data as cap
import preprocess_dataset as prep
import train_cnn as trainer

MODEL_PATH = trainer.MODEL_OUT  # digit_cnn_model.keras


def normalize_for_model(data_2d):
    """Exactly the same preparation used for training (background removal + scaling)."""
    x = prep.prepare_sample(data_2d)
    return x[np.newaxis, ..., np.newaxis]  # add batch + channel dims


class DigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Radar In-Air Digit Recognition")
        self.root.geometry("980x620")

        self.client = None          # a121.Client, connected lazily on first Start
        self.model = None           # loaded CNN, if a trained model exists
        self.last_sample = None     # most recent raw (70, 105) capture
        self.sample_saved = False   # True once the current capture has been saved to dataset/
        self.msg_queue = queue.Queue()
        self.timer_t0 = None        # set while the radar is recording (drives the on-screen timer)

        self._build_ui()
        self._try_load_model()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(150, self._poll_queue)

    # ---------------- UI layout ----------------
    def _build_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)

        right = ttk.Frame(main, width=280)
        right.pack(side="right", fill="y", padx=(16, 0))

        # --- Matplotlib 2D map ---
        # Captured data_2d has shape (NUM_FRAMES, NUM_POINTS) = (time, range).
        # We want range on the Y-axis and time on the X-axis, so we transpose
        # it before plotting (see _update_map below) and set up the blank
        # placeholder here with the axes already swapped to match.
        self.fig = Figure(figsize=(5.5, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("2D Range-Time Map")
        self.ax.set_xlabel("Time (frame)")
        self.ax.set_ylabel("Range (point)")
        self.im = self.ax.imshow(
            np.zeros((105, 70)), aspect="auto", cmap="viridis", origin="lower"
        )
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # --- Right-hand controls ---
        self.countdown_label = ttk.Label(
            right, text="", font=("Segoe UI", 36, "bold"), anchor="center"
        )
        self.countdown_label.pack(pady=(0, 4), fill="x")

        self.timer_label = ttk.Label(
            right, text="Timer: 3.0 s", font=("Segoe UI", 16), anchor="center",
            foreground="#555"
        )
        self.timer_label.pack(pady=(0, 10), fill="x")

        self.start_btn = ttk.Button(right, text="Start", command=self._on_start)
        self.start_btn.pack(fill="x", pady=4)

        ttk.Separator(right).pack(fill="x", pady=10)

        ttk.Label(right, text="Predicted digit:", font=("Segoe UI", 11)).pack(anchor="w")
        self.pred_label = ttk.Label(
            right, text="-", font=("Segoe UI", 48, "bold"), foreground="#1c4f9c"
        )
        self.pred_label.pack(pady=(0, 4))
        self.conf_label = ttk.Label(right, text="", font=("Segoe UI", 10))
        self.conf_label.pack(pady=(0, 10))

        ttk.Separator(right).pack(fill="x", pady=10)

        ttk.Label(right, text="Correct digit (for saving):").pack(anchor="w")
        self.digit_var = tk.IntVar(value=0)
        self.digit_spin = ttk.Spinbox(
            right, from_=0, to=9, textvariable=self.digit_var, width=5, state="readonly"
        )
        self.digit_spin.pack(anchor="w", pady=(2, 10))

        self.save_only_btn = ttk.Button(
            right, text="Save only (no retrain)", command=self._on_save_only
        )
        self.save_only_btn.pack(fill="x", pady=4)
        self.save_only_btn.state(["disabled"])  # nothing to save until a capture exists

        self.save_btn = ttk.Button(
            right, text="Save && Retrain", command=self._on_save
        )
        self.save_btn.pack(fill="x", pady=4)
        self.save_btn.state(["disabled"])  # nothing to save until a capture exists

        ttk.Separator(right).pack(fill="x", pady=10)

        self.status_label = ttk.Label(
            right, text="Ready.", font=("Segoe UI", 9), wraplength=260, foreground="#555"
        )
        self.status_label.pack(anchor="w", pady=(4, 0))

    # ---------------- Model loading ----------------
    def _try_load_model(self):
        if MODEL_PATH.exists():
            try:
                self.model = tf.keras.models.load_model(MODEL_PATH)
                self._set_status(f"Loaded trained model from '{MODEL_PATH}'.")
            except Exception as e:
                self.model = None
                self._set_status(f"Found '{MODEL_PATH}' but couldn't load it: {e}")
        else:
            self._set_status(
                "No trained model yet. Capture samples, use Save & Retrain, "
                "and a model will be trained automatically."
            )

    # ---------------- Start / capture ----------------
    def _on_start(self):
        self.start_btn.state(["disabled"])
        self.save_btn.state(["disabled"])
        self.save_only_btn.state(["disabled"])
        self.countdown_label.config(text="")
        self._set_status("Starting capture...")
        threading.Thread(target=self._capture_worker, daemon=True).start()

    def _capture_worker(self):
        try:
            if self.client is None:
                self.msg_queue.put(("status", "Connecting to sensor..."))
                self.client = cap.connect_sensor()

            for n in ["3", "2", "1", "GO!"]:
                self.msg_queue.put(("countdown", n))
                time.sleep(0.7)

            self.msg_queue.put(("status", "Capturing (3 seconds)... draw the digit now"))

            def _on_rec_start():
                cap.beep_start()                       # low, soft beep
                self.msg_queue.put(("timer_start", None))

            def _on_rec_end():
                cap.beep_end()
                self.msg_queue.put(("timer_stop", None))

            data_2d = cap.capture_one_sample(
                self.client, on_start=_on_rec_start, on_end=_on_rec_end
            )
            self.last_sample = data_2d
            self.sample_saved = False
            self.msg_queue.put(("map", data_2d))

            if self.model is not None:
                x = normalize_for_model(data_2d)
                probs = self.model.predict(x, verbose=0)[0]
                digit = int(np.argmax(probs))
                conf = float(probs[digit])
                self.msg_queue.put(("prediction", (digit, conf)))
            else:
                self.msg_queue.put(("prediction", None))

            self.msg_queue.put(("status", "Capture complete. Correct the digit below if needed, then Save & Retrain."))
        except Exception as e:
            self.msg_queue.put(("error", f"Capture failed: {e}"))
            # try to recover the connection for next time, same as capture_digit_data.py
            try:
                if self.client is not None:
                    self.client.close()
            except Exception:
                pass
            self.client = None
        finally:
            self.msg_queue.put(("countdown", ""))
            self.msg_queue.put(("enable_start", None))
            self.msg_queue.put(("enable_save", None))

    # ---------------- Save & retrain ----------------
    def _on_save(self):
        if self.last_sample is None:
            messagebox.showwarning("No capture", "Capture a sample first (Start).")
            return
        digit = self.digit_var.get()
        self.save_btn.state(["disabled"])
        self.save_only_btn.state(["disabled"])
        self.start_btn.state(["disabled"])
        self._set_status(f"Saving sample as digit {digit}...")
        threading.Thread(target=self._save_retrain_worker, args=(digit,), daemon=True).start()

    def _on_save_only(self):
        """Saves the current capture under the chosen digit. No retraining."""
        if self.last_sample is None or self.sample_saved:
            return
        digit = self.digit_var.get()
        idx = cap.next_sample_index(digit)
        cap.save_sample(self.last_sample, digit, idx)
        self.sample_saved = True
        self.save_only_btn.state(["disabled"])   # stop accidental double-saving
        self._set_status(
            f"Saved as digit {digit} (sample #{idx}). Press Start for the next one, "
            f"or Save && Retrain when you have enough samples."
        )

    def _save_retrain_worker(self, digit):
        try:
            if not self.sample_saved:
                idx = cap.next_sample_index(digit)
                cap.save_sample(self.last_sample, digit, idx)
                self.sample_saved = True
            self.msg_queue.put(("status", "Saved. Rebuilding dataset..."))

            prep.main()  # rewrites digits_dataset.npz from everything in dataset/

            self.msg_queue.put(("status", "Training CNN on updated dataset..."))
            trainer.main()  # trains and saves digit_cnn_model.keras

            self.msg_queue.put(("status", "Reloading updated model..."))
            self.model = tf.keras.models.load_model(MODEL_PATH)
            self.msg_queue.put(("status", "Done - model retrained and reloaded."))
        except Exception as e:
            self.msg_queue.put(("error", f"Save/retrain failed: {e}"))
        finally:
            self.msg_queue.put(("enable_start", None))
            self.msg_queue.put(("enable_save", None))

    # ---------------- Queue polling (keeps Tk calls on the main thread) ----------------
    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "status":
                    self._set_status(payload)
                elif kind == "countdown":
                    self.countdown_label.config(text=payload)
                elif kind == "timer_start":
                    self.timer_t0 = time.time()
                    self._tick_timer()
                elif kind == "timer_stop":
                    self.timer_t0 = None
                    self.timer_label.config(text="Timer: 0.0 s", foreground="#555")
                elif kind == "map":
                    self._update_map(payload)
                elif kind == "prediction":
                    self._update_prediction(payload)
                elif kind == "error":
                    self._set_status(payload)
                    messagebox.showerror("Error", payload)
                elif kind == "enable_start":
                    self.start_btn.state(["!disabled"])
                elif kind == "enable_save":
                    if self.last_sample is not None:
                        self.save_btn.state(["!disabled"])
                        if not self.sample_saved:
                            self.save_only_btn.state(["!disabled"])
        except queue.Empty:
            pass
        self.root.after(150, self._poll_queue)

    def _tick_timer(self):
        """Counts the 3 s capture window down on screen (runs while timer_t0 is set)."""
        if self.timer_t0 is None:
            return
        remaining = max(0.0, cap.CAPTURE_SECONDS - (time.time() - self.timer_t0))
        self.timer_label.config(text=f"Recording: {remaining:.1f} s", foreground="#c0392b")
        self.root.after(50, self._tick_timer)

    def _update_map(self, data_2d):
        # data_2d comes in as (frames, range_points) = (time, range).
        # Transpose to (range_points, frames) so range sits on the Y-axis
        # and time sits on the X-axis, per the layout you asked for.
        # RAW data is shown as-is: no background removal, no clipping.
        plot_data = data_2d.T.astype(np.float32)

        self.im.set_data(plot_data)
        self.im.set_clim(vmin=plot_data.min(), vmax=plot_data.max())
        self.ax.set_xlim(0, plot_data.shape[1])   # time frames, 0 -> 70
        self.ax.set_ylim(0, plot_data.shape[0])   # range points, 0 -> 105 (bottom to top)
        self.canvas.draw_idle()

    def _update_prediction(self, result):
        if result is None:
            self.pred_label.config(text="?")
            self.conf_label.config(text="No trained model yet")
            self.digit_var.set(0)
            return
        digit, conf = result
        self.pred_label.config(text=str(digit))
        self.conf_label.config(text=f"Confidence: {conf:.1%}")
        # NOTE: the digit box is NOT auto-filled any more - you must set the\n        # digit you actually drew before pressing Save (prevents wrong labels).

    def _set_status(self, text):
        self.status_label.config(text=text)

    def _on_close(self):
        try:
            if self.client is not None:
                self.client.close()
        except Exception:
            pass
        self.root.destroy()


def main():
    root = tk.Tk()
    DigitApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
