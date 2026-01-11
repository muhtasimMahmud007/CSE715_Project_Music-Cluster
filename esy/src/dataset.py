import os
import numpy as np
import torch
import librosa
from torch.utils.data import Dataset


class GTZANMFCCDataset(Dataset):
    def __init__(self, root_dir, n_mfcc=40, duration=3.0, sr=22050):
        """
        root_dir: path to 'genres' folder, e.g. r'I:\\715\\data\\genres'
        Assumes .wav files in subfolders: genres/<genre>/*.wav
        """
        self.root_dir = root_dir
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.duration = duration
        self.max_len = int(sr * duration)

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

        print("GTZANMFCCDataset: found", len(self.filepaths), "audio files")

    def __len__(self):
        return len(self.filepaths)

    def _load_audio(self, path):
        try:
            y, sr = librosa.load(path, sr=self.sr, mono=True)
        except Exception:
            y = np.zeros(self.max_len, dtype=np.float32)
            sr = self.sr

        if len(y) < self.max_len:
            y = librosa.util.fix_length(y, size=self.max_len)
        else:
            y = y[:self.max_len]

        return torch.from_numpy(y).unsqueeze(0)  # (1, T)

    def _wav_to_mfcc(self, wav):
        y = wav.squeeze(0).numpy()
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=self.sr,
            n_mfcc=self.n_mfcc
        )  # (n_mfcc, time)
        return torch.from_numpy(mfcc)

    def __getitem__(self, idx):
        path = self.filepaths[idx]
        label_name = self.labels[idx]

        wav = self._load_audio(path)
        mfcc = self._wav_to_mfcc(wav)      # (n_mfcc, T)
        x = mfcc.flatten().float()         # (D,)

        # Per-example normalization
        mean = x.mean()
        std = x.std()
        x = (x - mean) / (std + 1e-8)

        y = self.genres.index(label_name)
        return x, y
