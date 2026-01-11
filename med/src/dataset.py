import os
import numpy as np
import torch
import librosa
from torch.utils.data import Dataset


class GTZANLogMelDataset(Dataset):
    """
    Returns:
      x: (1, n_mels, n_frames) float32 tensor (normalized per-example)
      y: int genre index
    """
    def __init__(
        self,
        root_dir,
        sr=22050,
        duration=3.0,
        n_fft=1024,
        hop_length=512,
        n_mels=64,
        fmin=20,
        fmax=None,
        verbose=True
    ):
        self.root_dir = root_dir
        self.sr = sr
        self.duration = duration
        self.max_len = int(sr * duration)

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.verbose = verbose

        self.filepaths = []
        self.labels = []

        self.genres = sorted(
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        )

        for g in self.genres:
            g_dir = os.path.join(root_dir, g)
            for f in os.listdir(g_dir):
                if f.lower().endswith(".wav"):
                    self.filepaths.append(os.path.join(g_dir, f))
                    self.labels.append(g)

        if self.verbose:
            print("GTZANLogMelDataset: found", len(self.filepaths), "audio files")

        # Expected frame count for fixed-length waveform
        self.n_frames = 1 + max(0, (self.max_len - self.n_fft) // self.hop_length)

        self._failed_loads = 0

    def __len__(self):
        return len(self.filepaths)

    def _load_audio(self, path):
        try:
            y, _ = librosa.load(path, sr=self.sr, mono=True)
        except Exception:
            self._failed_loads += 1
            y = np.zeros(self.max_len, dtype=np.float32)

        if len(y) < self.max_len:
            y = librosa.util.fix_length(y, size=self.max_len)
        else:
            y = y[:self.max_len]

        return y.astype(np.float32)

    def _wav_to_logmel(self, y):
        S = librosa.feature.melspectrogram(
            y=y,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
            power=2.0
        )  # (n_mels, frames)

        logS = librosa.power_to_db(S, ref=np.max).astype(np.float32)

        # Enforce exact frame count
        if logS.shape[1] < self.n_frames:
            pad = self.n_frames - logS.shape[1]
            logS = np.pad(logS, ((0, 0), (0, pad)), mode="constant")
        elif logS.shape[1] > self.n_frames:
            logS = logS[:, :self.n_frames]

        return logS

    def __getitem__(self, idx):
        path = self.filepaths[idx]
        label_name = self.labels[idx]

        y = self._load_audio(path)
        logmel = self._wav_to_logmel(y)  # (n_mels, n_frames)

        x = torch.from_numpy(logmel).unsqueeze(0)  # (1, n_mels, n_frames)

        # Per-example normalization
        mean = x.mean()
        std = x.std()
        x = (x - mean) / (std + 1e-8)

        y_idx = self.genres.index(label_name)
        return x, y_idx
