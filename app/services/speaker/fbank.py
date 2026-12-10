"""Log-mel filterbank features ("fbank"), as Kaldi / torchaudio.compliance.kaldi.fbank computes
them with WeSpeaker's inference settings: 80 mel bins, 25 ms frames every 10 ms, Hamming window,
no dither, no energy. Plain numpy, so no torchaudio dependency.
"""

import numpy as np

SAMPLE_RATE = 16_000
FRAME_LENGTH = 400  # 25 ms
FRAME_SHIFT = 160  # 10 ms
N_FFT = 512  # frame length rounded up to a power of two
NUM_MEL_BINS = 80
LOW_FREQ = 20.0
PREEMPHASIS = 0.97
_EPS = float(np.finfo(np.float32).eps)


def _mel(freq: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(freq) / 700.0)


def _mel_banks() -> np.ndarray:
    """[NUM_MEL_BINS, N_FFT // 2 + 1] triangular filters, equally spaced on the mel scale."""
    num_fft_bins = N_FFT // 2
    mel_low, mel_high = _mel(LOW_FREQ), _mel(SAMPLE_RATE / 2)
    delta = (mel_high - mel_low) / (NUM_MEL_BINS + 1)
    bin_mels = _mel(np.arange(num_fft_bins) * SAMPLE_RATE / N_FFT)
    banks = np.zeros((NUM_MEL_BINS, num_fft_bins + 1), dtype=np.float64)  # Nyquist bin: 0
    for m in range(NUM_MEL_BINS):
        left = mel_low + m * delta
        center, right = left + delta, left + 2 * delta
        up = (bin_mels - left) / (center - left)
        down = (right - bin_mels) / (right - center)
        banks[m, :num_fft_bins] = np.maximum(0.0, np.minimum(up, down))
    return banks


_BANKS = _mel_banks()
_WINDOW = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(FRAME_LENGTH) / (FRAME_LENGTH - 1))


def fbank(samples: np.ndarray) -> np.ndarray:
    """[num_frames, 80] log-mel features of 16 kHz audio given in int16 scale (-32768..32767).
    Fewer than 400 samples -> 0 frames."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.size < FRAME_LENGTH:
        return np.zeros((0, NUM_MEL_BINS), dtype=np.float32)
    num_frames = 1 + (samples.size - FRAME_LENGTH) // FRAME_SHIFT
    index = np.arange(FRAME_LENGTH)[None, :] + FRAME_SHIFT * np.arange(num_frames)[:, None]
    frames = samples[index]
    frames = frames - frames.mean(axis=1, keepdims=True)  # remove DC offset
    # Pre-emphasis; the first sample is emphasized against itself (Kaldi).
    previous = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = (frames - PREEMPHASIS * previous) * _WINDOW
    power = np.abs(np.fft.rfft(frames, n=N_FFT)) ** 2
    return np.log(np.maximum(power @ _BANKS.T, _EPS)).astype(np.float32)
