"""DualTalk evaluation inputs: two audio streams and observed partner motion."""

from pathlib import Path
import warnings

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import Wav2Vec2Processor

from .motion import load_motion, partner_name
from .timing import SAMPLE_RATE


class ConversationDataset(Dataset):
    def __init__(self, data_dir, wav2vec_name, limit=None, require_targets=False):
        self.data_dir = Path(data_dir)
        if not self.data_dir.is_dir():
            raise FileNotFoundError(self.data_dir)
        self.names = []
        incomplete = []
        for path in sorted(self.data_dir.glob("*.wav")):
            if not path.stem.endswith(("speaker1", "speaker2")):
                continue
            partner = partner_name(path.stem)
            needed = [self.data_dir / (partner + suffix) for suffix in (".wav", ".npz")]
            if not all(item.is_file() for item in needed):
                incomplete.append(path.stem)
                continue
            self.names.append(path.stem)
        if incomplete:
            warnings.warn("Skipping {} targets with missing partner inputs: {}".format(
                len(incomplete), ", ".join(incomplete[:5])))
        if limit is not None:
            self.names = self.names[:limit]
        if not self.names:
            raise ValueError("No complete DualTalk inputs found in " + str(self.data_dir))
        if require_targets:
            missing = [name for name in self.names if not (self.data_dir / (name + ".npz")).is_file()]
            if missing:
                raise FileNotFoundError("Evaluation requires target motion for: " + ", ".join(missing[:5]))
        self.processor = Wav2Vec2Processor.from_pretrained(wav2vec_name)

    def __len__(self):
        return len(self.names)

    def _audio(self, name):
        waveform, _ = librosa.load(str(self.data_dir / (name + ".wav")), sr=SAMPLE_RATE)
        if waveform.size == 0 or not np.isfinite(waveform).all():
            raise ValueError("Empty or non-finite audio: " + name)
        values = self.processor(waveform, sampling_rate=SAMPLE_RATE).input_values[0]
        return torch.from_numpy(np.asarray(values, dtype=np.float32))

    def __getitem__(self, index):
        name = self.names[index]
        partner = partner_name(name)
        # Target GT motion is not read during inference.
        motion = load_motion(self.data_dir / (partner + ".npz")).astype(np.float32)
        return name, self._audio(name), self._audio(partner), torch.from_numpy(motion)
