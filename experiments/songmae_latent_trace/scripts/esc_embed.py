"""ESC-50: per-clip features on a 100 ms grid (50 steps per 5 s clip).

Writes esc/feats.npz with
  songmae  (2000, 50, 1536)  SongMAE layer 6, mean over each 100 ms
  dasheng  (2000, 50, 768)   Dasheng base (self-supervised general audio), mean over each 100 ms
  level    (2000, 50)        dB relative to the clip's loudest step
  centroid (2000, 50)        spectral centroid, Hz
  tonal    (2000, 50)        -10 log10(spectral flatness), dB (0 = noise-like, large = tonal)
  clap     (2000, 50)        CLAP zero-shot logits over the 50 class names (reference only)
  target, fold, esc10, files, classes

Run with the repo's python in isolated mode (-I): the audio is downloaded data.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = Path("/home/george-vengrovski/Documents/projects/songmae-song-lab")
ESC = Path("/home/george-vengrovski/Documents/data/zero_shot_tasks/esc50/ESC-50-master")
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(HERE / "extra_pkgs"))
OUT = HERE / "esc"
OUT.mkdir(exist_ok=True)
STEPS, SR = 50, 32000


def main():
    import librosa
    from songmae_lab.model import SongMAEBackend

    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv")))
    classes = [None] * 50
    for r in rows:
        classes[int(r["target"])] = r["category"].replace("_", " ")
    n = len(rows)

    backend = SongMAEBackend(layers=(5,))
    cfg = backend.config
    import dasheng
    dash = dasheng.dasheng_base().eval().cuda()
    from transformers import ClapModel, ClapProcessor
    clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval().cuda()
    proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    with torch.no_grad():
        tok = proc(text=[f"This is a sound of {c}." for c in classes], return_tensors="pt", padding=True)
        text = clap.get_text_features(**{k: v.cuda() for k, v in tok.items()})
        text = text / text.norm(dim=-1, keepdim=True)

    out = dict(songmae=np.zeros((n, STEPS, backend.feature_dim), np.float16), dasheng=np.zeros((n, STEPS, 768), np.float16),
               level=np.zeros((n, STEPS), np.float32), centroid=np.zeros((n, STEPS), np.float32),
               tonal=np.zeros((n, STEPS), np.float32), clap=np.zeros((n, 50), np.float32))
    for i, r in enumerate(rows):
        y, _ = librosa.load(str(ESC / "audio" / r["filename"]), sr=SR, mono=True)
        y = np.pad(y, (0, max(0, 5 * SR - len(y))))[:5 * SR]
        # SongMAE: same log-mel as songmae_lab.spectra.wav_to_logmel, 5 ms frames
        mel = librosa.feature.melspectrogram(y=y, sr=cfg.audio_sr, n_fft=cfg.audio_fft, hop_length=cfg.audio_hop_size,
                                             power=2.0, n_mels=cfg.mels, fmin=20, fmax=cfg.audio_sr // 2)
        spec = librosa.power_to_db(mel, ref=np.max, top_db=None).astype(np.float32)[:, :1000]
        f = backend.embed_spectrogram(spec, layers=(5,))[0]
        out["songmae"][i] = f.reshape(STEPS, 20, -1).mean(1)
        # acoustic descriptors from the linear spectrogram
        S = np.abs(librosa.stft(y, n_fft=1024, hop_length=160)[:, :1000]) ** 2 + 1e-12
        S = S.reshape(S.shape[0], STEPS, 20).mean(2)
        freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)
        power = S.sum(0)
        out["level"][i] = 10 * np.log10(power / power.max())
        out["centroid"][i] = (freqs[:, None] * S).sum(0) / power
        out["tonal"][i] = -10 * np.log10(np.exp(np.log(S).mean(0)) / S.mean(0))
        with torch.no_grad():
            y16 = torch.from_numpy(librosa.resample(y, orig_sr=SR, target_sr=16000)).float().cuda()[None]
            d = dash(y16)[0].float().cpu().numpy()  # (frames, 768), 40 ms per frame
            step = np.minimum((np.arange(len(d)) * 0.04 / 0.1).astype(int), STEPS - 1)
            out["dasheng"][i] = np.stack([d[step == s].mean(0) for s in range(STEPS)])
            y48 = librosa.resample(y, orig_sr=SR, target_sr=48000)
            a = proc(audios=y48, sampling_rate=48000, return_tensors="pt")
            e = clap.get_audio_features(**{k: v.cuda() for k, v in a.items()})
            out["clap"][i] = ((e / e.norm(dim=-1, keepdim=True)) @ text.T)[0].cpu().numpy()
        if i % 200 == 0:
            print(i, flush=True)
    np.savez(OUT / "feats.npz", **out, target=np.array([int(r["target"]) for r in rows]),
             fold=np.array([int(r["fold"]) for r in rows]), esc10=np.array([r["esc10"] == "True" for r in rows]),
             files=np.array([r["filename"] for r in rows]), classes=np.array(classes))
    print("EMBED_DONE")


if __name__ == "__main__":
    main()
