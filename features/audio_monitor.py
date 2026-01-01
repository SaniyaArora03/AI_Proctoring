import sounddevice as sd
import numpy as np

AUDIO_THRESHOLD = 0.02  # tweakable

def get_audio_activity(duration=1, fs=44100):
    recording = sd.rec(int(duration * fs),
                        samplerate=fs,
                        channels=1,
                        dtype='float64')
    sd.wait()
    volume = np.linalg.norm(recording) / len(recording)
    return volume > AUDIO_THRESHOLD, volume
