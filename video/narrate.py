"""Synthesize the voiceover line by line and derive the video timeline from it.

Usage: python narrate.py MODEL OUT_DIR [VOICE]
  MODEL is either a Kokoro model directory (holding kokoro-v1.0.onnx and voices-v1.0.bin,
  default voice "af_heart") or a Piper .onnx voice file.
Writes OUT_DIR/voice.wav (48 kHz mono) and OUT_DIR/timeline.json.
Scene boundaries are snapped up to the music's beat grid (0.5 s at 120 BPM).
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np

SR = 48000
BEAT = 0.5
GAP = 0.35        # pause between lines
LEAD = 0.6        # silence at the start of each scene
TAIL = 0.8        # hold after the last line of a scene

# (scene id, [(spoken text, subtitle text)])
SCENES = [
    ("problem", [
        ("Reasoning models change their minds as they think. On hard problems, that can cost them the answer.",
         "Reasoning models change their minds as they think. On hard problems, that can cost them the answer."),
        ("This model found the right answer at token six hundred and twenty-four, and held it for over nine hundred tokens.",
         "This model found the right answer at token 624, and held it for over 900 tokens."),
        ("Then it changed one bracket, and got it wrong.",
         "Then it changed one bracket, and got it wrong."),
    ]),
    ("context", [
        ("Researchers call this underthinking. Wrong answers come with far more switching.",
         "Researchers call this underthinking: wrong answers come with far more switching."),
        ("We checked eight thousand, four hundred and eighty traces from four small open models. Same pattern.",
         "We checked 8,480 traces from four small open models. Same pattern."),
        ("On hard problems, wrong traces switch answers more than twice as often.",
         "On hard problems, wrong traces switch answers more than twice as often."),
    ]),
    ("solution", [
        ("So we tested a simple fix, and wrote down our hypotheses before looking. We call it Anchor.",
         "So we tested a simple fix, and wrote down our hypotheses before looking. We call it Anchor."),
        ("Every answer the model held gets a vote, weighted by how long it held it.",
         "Every answer the model held gets a vote, weighted by how long it held it."),
        ("A late, wrong switch can no longer override a good earlier answer.",
         "A late, wrong switch can no longer override a good earlier answer."),
    ]),
    ("results", [
        ("It failed. On hard problems, voting was seven to twelve points worse than the final answer, on every model.",
         "It failed. On hard problems, voting was 7–12 points worse than the final answer, on every model."),
        ("Here's why. This model said three, for sixteen hundred tokens. Then, at the very end, it fixed it to minus three. The vote picks three.",
         "Here's why. This model said 3 for 1,600 tokens. Then, at the very end, it fixed it to −3. The vote picks 3."),
        ("Small models fix a wrong answer twelve to forty-three times as often as they drop a right one.",
         "Small models fix a wrong answer 12–43× as often as they drop a right one."),
    ]),
    ("outro", [
        ("So keep the final answer. And if you need a warning sign, thinking length works best.",
         "So keep the final answer. And if you need a warning sign, thinking length works best."),
        ("Anchor. A pre-registered negative result. Paper, code and Colab are open source.",
         "Anchor. A pre-registered negative result. Paper, code and Colab are open source."),
    ]),
]


_KOKORO = None


def synth(model, text, path, voice=None):
    global _KOKORO
    if os.path.isdir(model):  # Kokoro (Apache-2.0): natural prosody
        if _KOKORO is None:
            from kokoro_onnx import Kokoro
            _KOKORO = Kokoro(os.path.join(model, "kokoro-v1.0.onnx"), os.path.join(model, "voices-v1.0.bin"))
        x, sr = _KOKORO.create(text, voice=voice or "af_heart", speed=1.0, lang="en-us")
        x = np.asarray(x, dtype=float)
    else:  # Piper
        subprocess.run([sys.executable, "-m", "piper", "-m", model, "-f", path, "--length-scale", "1.02"],
                       input=text.encode(), check=True, capture_output=True)
        with wave.open(path) as w:
            sr, n = w.getframerate(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype="<i2").astype(float) / 32768
    # resample to 48 kHz (linear interpolation is fine for speech at this ratio)
    t_new = np.arange(int(len(x) * SR / sr)) / SR
    y = np.interp(t_new, np.arange(len(x)) / sr, x)
    # trim leading/trailing silence
    idx = np.flatnonzero(np.abs(y) > 0.01)
    return y[max(0, idx[0] - 480): idx[-1] + 2400] if len(idx) else y


def main():
    model, out = sys.argv[1], sys.argv[2]
    voice = sys.argv[3] if len(sys.argv) > 3 else None
    pieces, scenes, subs = [], [], []
    t = 0.0
    for sid, lines in SCENES:
        start = t
        t += LEAD
        cues = []
        for k, (spoken, shown) in enumerate(lines):
            y = synth(model, spoken, f"{out}/line-{sid}-{k}.wav", voice)
            cues.append(round(t, 3))
            pieces.append((t, y))
            subs.append({"t0": round(t, 3), "t1": round(t + len(y) / SR, 3), "text": shown})
            t += len(y) / SR + GAP
        t += TAIL - GAP
        end = math.ceil(t / BEAT) * BEAT
        scenes.append({"id": sid, "start": start, "end": end, "cues": cues})
        t = end
    total = t + 0.5
    voice = np.zeros(int(total * SR))
    for t0, y in pieces:
        i = int(t0 * SR)
        voice[i:i + len(y)] += y
    voice /= max(1e-9, np.abs(voice).max()) / 0.9
    with wave.open(f"{out}/voice.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((voice * 32767).astype("<i2").tobytes())
    json.dump({"duration": total, "scenes": scenes, "subs": subs}, open(f"{out}/timeline.json", "w"), indent=1)
    print(f"voice: {total:.1f} s, scenes: " + ", ".join(f"{s['id']} {s['start']:.1f}-{s['end']:.1f}" for s in scenes))


if __name__ == "__main__":
    main()
