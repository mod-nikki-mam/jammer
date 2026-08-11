import sys
import numpy as np
import sounddevice as sd
from scipy import signal

SAMPLE_RATE = 44100
CHUNK_SIZE = (
    512 * 2  # frames per callback; lower = more responsive drift, higher = less CPU
)
VOLUME = 0.6  # 0.0 to 1.0

# Speech band
BAND_LOW = 300
BAND_HIGH = 3400

# Formant drift: each formant wanders within a frequency range at a random rate.
# Real vowel formants (F1, F2, F3) roughly sit in these bands.
FORMANT_RANGES = [
    (300, 900),  # F1
    (900, 2200),  # F2
    (2200, 3200),  # F3
]
FORMANT_Q = 10.0  # sharpness of each peak; higher = more resonant / speech-like


def make_bandpass(low, high, fs):
    """Butterworth bandpass to constrain noise to speech frequencies."""
    nyq = fs / 2
    b, a = signal.butter(4, [low / nyq, high / nyq], btype="band")
    return b, a


def make_formant_filter(freq, q, fs):
    """Single resonant peak (bandpass with narrow bandwidth) at `freq` Hz."""
    nyq = fs / 2
    bw = freq / q  # bandwidth in Hz
    low = (freq - bw / 2) / nyq
    high = (freq + bw / 2) / nyq
    low = max(low, 1e-4)
    high = min(high, 0.9999)
    b, a = signal.butter(2, [low, high], btype="band")
    return b, a


class FormantDrifter:
    """Tracks one formant frequency that wanders randomly over time."""

    def __init__(self, f_min, f_max):
        self.f_min = f_min
        self.f_max = f_max
        self.freq = np.random.uniform(f_min, f_max)
        # drift speed in Hz per sample; controls how fast the formant moves
        self.speed = np.random.uniform(0.02, 0.1)

    def step(self):
        """Move frequency by a small random amount, bounce at boundaries."""
        delta = np.random.randn() * self.speed
        self.freq = np.clip(self.freq + delta, self.f_min, self.f_max)
        return self.freq


class Jammer:
    def __init__(
        self, to_bytes=True, sample_rate=SAMPLE_RATE, chunk=CHUNK_SIZE, volume=VOLUME
    ):
        self.fs = sample_rate
        self.chunk = chunk
        self.volume = volume

        self.bp_b, self.bp_a = make_bandpass(BAND_LOW, BAND_HIGH, self.fs)
        # IIR filter state for bandpass (carries over between chunks so no clicks)
        self.bp_zi = signal.lfilter_zi(self.bp_b, self.bp_a)
        self.to_bytes = to_bytes

        self.drifters = [FormantDrifter(lo, hi) for lo, hi in FORMANT_RANGES]
        # per-formant filter states
        self.f_zi = []
        for d in self.drifters:
            b, a = make_formant_filter(d.freq, FORMANT_Q, self.fs)
            zi = signal.lfilter_zi(b, a)
            self.f_zi.append(zi)

    def generate_chunk(self):
        # White noise base
        noise = np.random.randn(self.chunk).astype(np.float32)

        # Bandpass to speech range
        noise, self.bp_zi = signal.lfilter(self.bp_b, self.bp_a, noise, zi=self.bp_zi)

        # Accumulate formant-filtered copies on top (adds speech-like resonances)
        formant_mix = np.zeros(self.chunk, dtype=np.float32)
        for i, drifter in enumerate(self.drifters):
            freq = drifter.step()
            b, a = make_formant_filter(freq, FORMANT_Q, self.fs)
            # rescale zi in case filter coefficients changed
            zi_scaled = self.f_zi[i] * signal.lfilter_zi(b, a)
            filtered, new_zi = signal.lfilter(b, a, noise, zi=zi_scaled)
            self.f_zi[i] = new_zi
            formant_mix += filtered.astype(np.float32)

        # Blend: 40% flat band-limited noise + 60% formant-shaped noise
        out = 0.4 * noise + 0.6 * formant_mix

        # Normalise chunk to prevent clipping
        peak = np.max(np.abs(out))
        if peak > 0:
            out /= peak

        return (out * self.volume).astype(np.float32)

    def callback(self, outdata, frames, time, status):
        chunk = self.generate_chunk()
        outdata[:, 0] = chunk  # mono; sounddevice expects shape (frames, channels)

    def run(self):
        print("Speech-shaped noise jammer running. Ctrl+C to stop.")
        print(
            f"Sample rate: {self.fs} Hz | Chunk: {self.chunk} | Volume: {self.volume}"
        )
        if not self.to_bytes:
            with sd.OutputStream(
                samplerate=self.fs,
                channels=1,
                blocksize=self.chunk,
                dtype="float32",
                callback=self.callback,
            ):
                try:
                    while True:
                        sd.sleep(1000)
                except KeyboardInterrupt:
                    print("\nStopped.")
        else:
            sys.stdout.buffer.write(b"")  # ensure binary mode
            print("Streaming raw f32le to stdout...", file=sys.stderr)
            try:
                while True:
                    chunk = self.generate_chunk()
                    sys.stdout.buffer.write(chunk.tobytes())
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Speech-shaped noise jammer")
    parser.add_argument(
        "--to_bytes",
        type=bool,
        default=True,
        help="toggles between outputting to device or raw bytes(for encoding into ffmpeg)",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=VOLUME,
        help=f"Output volume 0.0-1.0 (default {VOLUME})",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=CHUNK_SIZE,
        help=f"Chunk size in frames (default {CHUNK_SIZE})",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio output devices and exit",
    )
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
    else:
        Jammer(volume=args.volume, chunk=args.chunk, to_bytes=args.to_bytes).run()
