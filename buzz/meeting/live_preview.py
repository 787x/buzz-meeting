"""Best-effort local captions. No model or file work on capture threads."""
from collections import deque
from threading import Event, Thread
from time import monotonic

import numpy as np

from buzz.transcriber.live_segmenter import LiveSegmenter


class UnusedRemote:
    """Keep the existing pair of archive slots without opening any device."""

    sample_rate = 16000

    def start(self, on_audio, on_error=None):
        pass

    def stop(self):
        pass


def recommend_local_model(results):
    """Probe local files only. The widget polls without waiting for I/O."""
    from buzz.model_loader import ModelType, TranscriptionModel, WhisperModelSize

    for name in ("SMALL", "MEDIUM", "LARGEV3", "BASE", "TINY"):
        try:
            model = TranscriptionModel(ModelType.FASTER_WHISPER, WhisperModelSize[name])
            if model.get_local_model_path():
                results.append(name)
                return
        except Exception:
            continue


def local_model(size):
    from buzz.model_loader import ModelType, TranscriptionModel, WhisperModelSize

    for name in dict.fromkeys(("TINY", "BASE", size)):
        model = TranscriptionModel(ModelType.FASTER_WHISPER, WhisperModelSize[name])
        path = model.get_local_model_path()
        if path:
            from faster_whisper import WhisperModel

            return WhisperModel(
                path,
                device="cpu",
                compute_type="int8",
                cpu_threads=2,
                local_files_only=True,
            )
    return None


class LivePreview:
    def __init__(self, folder, sources, size, title):
        self.status = "Preparing local captions…"
        self.levels = {}
        self.lines = deque(maxlen=250)
        self.frames = deque(maxlen=300)
        self.done = Event()
        self.folder = folder
        self.size = size
        self.title = title
        self.segmenters = {}
        self.failed = False
        for role, source in sources.items():
            label = "Mic" if role.name == "MICROPHONE" else "Remote"
            try:
                self.segmenters[label] = LiveSegmenter(
                    source.sample_rate, 0.008, max_utterance_seconds=5
                )
                source.start(lambda samples, key=label: self.receive(key, samples))
            except Exception:
                self.levels[label] = (0, 0)
        Thread(target=self.run, daemon=True, name="Meeting captions").start()

    def receive(self, label, samples):
        if not self.done.is_set() and samples.size:
            self.levels[label] = (monotonic(), float(np.max(np.abs(samples))))
            if not self.failed:
                self.frames.append((label, samples.copy()))

    def run(self):
        try:
            if self.title:
                (self.folder / "title.txt").write_text(self.title, encoding="utf8")
            model = local_model(self.size)
            if model is None:
                self.status = (
                    "Recording without captions. Install a local Faster Whisper model."
                )
                return
            self.status = "Live captions"
            while not self.done.is_set():
                try:
                    label, samples = self.frames.popleft()
                except IndexError:
                    self.done.wait(0.05)
                    continue
                segmenter = self.segmenters[label]
                for audio in segmenter.push(samples):
                    if self.done.is_set():
                        return
                    if segmenter.sample_rate != 16000:
                        from scipy.signal import resample_poly

                        audio = resample_poly(audio, 16000, segmenter.sample_rate)
                    segments, _ = model.transcribe(
                        audio, beam_size=1, condition_on_previous_text=False
                    )
                    text = "".join(s.text for s in segments).strip()
                    if text:
                        line = f"{label}: {text}"
                        self.lines.append(line)
                        with (self.folder / "captions.txt").open(
                            "a", encoding="utf8"
                        ) as out:
                            out.write(line + "\n")
        except Exception:
            self.status = "Live captions unavailable. Recording continues."
        finally:
            self.failed = True
            self.frames.clear()
