
import difflib, json, os, re, sys
import librosa
import numpy as np
import torch
import whisper
from scipy.signal import stft

torch.set_num_threads(32)

def norm_words(s):
    s = re.sub(r"[^a-z\s]", " ", (s or "").lower()).strip()
    return s.split()

def levenshtein(a, b):
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(0 if a[i-1]==b[j-1] else 1))
    return dp[n][m]

man = json.load(open(sys.argv[1]))
# Load Whisper large-v3 on 128-core CPU (zero GPU contention!)
model = whisper.load_model("large-v3", device="cpu")
note_names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
maj_prof = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
min_prof = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

out = {}
for it in man:
    wav, sr = librosa.load(it["remote_wav"], sr=16000, mono=True)
    # 1. Whisper ASR on full mixed song + vocal-windowed segments
    w_res = model.transcribe(it["remote_wav"], language="en", fp16=False, condition_on_previous_text=False)
    hyp_txt = (w_res.get("text") or "").strip()
    segs = w_res.get("segments") or []
    avg_lp = round(float(np.mean([s.get("avg_logprob", -2.0) for s in segs])), 3) if segs else -2.0
    no_sp = round(float(np.mean([s.get("no_speech_prob", 1.0) for s in segs])), 3) if segs else 1.0

    ref_w = norm_words(it["lyrics"])
    hyp_w = norm_words(hyp_txt)
    wer = levenshtein(ref_w, hyp_w) / max(len(ref_w), 1)
    word_acc = max(0.0, 1.0 - wer)
    char_sim = difflib.SequenceMatcher(None, " ".join(ref_w), " ".join(hyp_w)).ratio()
    # Exact bag-of-words recall & missed target words
    matched_words = [w for w in ref_w if w in hyp_w]
    missed_words = [w for w in ref_w if w not in hyp_w]
    word_recall = len(matched_words) / max(len(ref_w), 1)

    # 2. Spectral / Key / Tempo / Vocal-Pocket DSP analysis
    f, t, Z = stft(wav, fs=sr, window="hann", nperseg=2048, noverlap=2048-256, nfft=2048)
    P = np.abs(Z)**2
    # Key detection
    chroma = np.zeros(12)
    mask = (f >= 65.0) & (f <= 2400.0)
    pcs = np.round(69.0 + 12.0 * np.log2(f[mask] / 440.0)).astype(int) % 12
    for pc, e in zip(pcs, P[mask].mean(axis=1)):
        chroma[pc] += e
    chroma /= (chroma.sum() + 1e-12)
    key_scores = []
    tgt_key_r = 0.0
    for sh in range(12):
        for md, prof in [("major", maj_prof), ("minor", min_prof)]:
            r = float(np.corrcoef(chroma, np.roll(prof, sh))[0, 1])
            kn = f"{note_names[sh]} {md}"
            key_scores.append((r, kn))
            if kn.lower() == it["key"].lower():
                tgt_key_r = r
    key_scores.sort(key=lambda x: x[0], reverse=True)
    best_r, best_key = key_scores[0]
    second_r, second_key = key_scores[1]
    top2_key_margin = round(float(best_r - second_r), 3)

    # Tonality
    m_ton = (f >= 60.0) & (f <= 3500.0)
    Pt = P[m_ton] + 1e-12
    tonality = float(1.0 - np.median(np.exp(np.mean(np.log(Pt), axis=0)) / np.mean(Pt, axis=0)))

    # Tempo (onset autocorr)
    flux = np.maximum(0.0, np.diff(np.log1p(P), axis=1)).sum(axis=0)
    flux -= flux.mean()
    ac = np.correlate(flux, flux, mode="full")[len(flux)-1:]
    ac /= (ac[0] + 1e-12)
    fps = sr / 256.0
    lmin, lmax = int(round(fps * 60.0 / 160.0)), int(round(fps * 60.0 / 65.0))
    blag = lmin + int(np.argmax(ac[lmin:lmax+1]))
    est_bpm = round(60.0 * fps / blag, 1)
    rhythm_ac = round(float(np.max(ac[lmin:lmax+1])), 3)

    # Vocal-Pocket Spectral Balance (during vocal phrases vs intro/outro instrumental!)
    voc_mask_t = np.zeros(len(t), dtype=bool)
    for ph in it["phrases"]:
        voc_mask_t |= (t >= ph["t_start"]) & (t <= ph["t_end"])
    inst_mask_t = ~voc_mask_t
    def band_db(f_lo, f_hi, tmask):
        bm = (f >= f_lo) & (f <= f_hi)
        if not np.any(tmask): return -80.0
        return round(float(10.0 * np.log10(np.mean(P[np.ix_(bm, tmask)]) + 1e-12)), 1)
    voc_formant_db = band_db(600, 3200, voc_mask_t)
    inst_formant_db = band_db(600, 3200, inst_mask_t)
    vocal_pocket_contrast_db = round(voc_formant_db - inst_formant_db, 1)
    sub_bass_db = band_db(60, 220, np.ones(len(t), dtype=bool))
    sibilant_db = band_db(3800, 7500, voc_mask_t)

    # Vocal melody pYIN tracking (high-passed >190 Hz during vocal phrases)
    wav_hp = librosa.effects.preemphasis(wav, coef=0.5)
    f0, voiced_flag, _ = librosa.pyin(wav_hp, fmin=185.0, fmax=620.0, sr=sr, hop_length=256)
    t_f0 = librosa.times_like(f0, sr=sr, hop_length=256)
    phrase_pitch_errs = []
    contour_rs = []
    for ph in it["phrases"]:
        notes = ph["notes_midi"]
        n_seg = len(notes)
        dt = (ph["t_end"] - ph["t_start"]) / n_seg
        obs_midi = []
        for idx_n, tgt_m in enumerate(notes):
            ts, te = ph["t_start"] + idx_n * dt, ph["t_start"] + (idx_n + 1) * dt
            m_t = (t_f0 >= ts + 0.05) & (t_f0 <= te - 0.05) & np.isfinite(f0)
            if np.any(m_t):
                med_m = float(np.median(librosa.hz_to_midi(f0[m_t])))
                obs_midi.append(med_m)
                phrase_pitch_errs.append(abs(med_m - tgt_m) * 100.0)
            else:
                obs_midi.append(np.nan)
        valid_pairs = [(o, e) for o, e in zip(obs_midi, notes) if np.isfinite(o)]
        if len(valid_pairs) >= 3 and np.std([x[0] for x in valid_pairs]) > 1e-4 and np.std([x[1] for x in valid_pairs]) > 1e-4:
            contour_rs.append(float(np.corrcoef([x[0] for x in valid_pairs], [x[1] for x in valid_pairs])[0, 1]))
    pitch_mae_c = round(float(np.median(phrase_pitch_errs)), 1) if phrase_pitch_errs else 999.0
    melody_r = round(float(np.mean(contour_rs)), 3) if contour_rs else 0.0

    # Dynamic range
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(P, axis=0) + 1e-12) + 1e-12)
    dyn_db = round(float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10)), 1)

    # Rule-based Non-LLM Diagnostic Feedback Text (ZERO LLM involved!)
    tips = []
    if word_recall < 0.85:
        tips.append(f"LYRIC INTELLIGIBILITY LOW: Whisper transcribed '{hyp_txt}' vs target '{it['lyrics']}' (word recall {100*word_recall:.0f}%, WER {100*wer:.0f}%, missed words: {missed_words}). Increase vocal formant peak prominence (F1/F2/F3 narrower bandwidths ~60-110 Hz, stronger contrast against valley floor), insert crisp 35-55 ms consonant stop closures/bursts and sharper /s, sh, f/ frication (4-7.5 kHz), and ensure clear syllable timing (~0.45-0.65 s per word).")
    else:
        tips.append(f"LYRIC INTELLIGIBILITY STRONG: Whisper transcribed '{hyp_txt}' (word recall {100*word_recall:.0f}%, char sim {100*char_sim:.0f}%). Polish any remaining missed words ({missed_words}) while preserving vocal naturalness.")
    if vocal_pocket_contrast_db < 4.0:
        tips.append(f"VOCAL MASKING DETECTED: Vocal-band (600-3200 Hz) contrast vs instrumental intro/outro is only {vocal_pocket_contrast_db:+.1f} dB. Duck background chord harmonics in 600-3200 Hz by an additional 6-10 dB during sung phrases while keeping bass (60-220 Hz) rich.")
    if pitch_mae_c > 80.0 or melody_r < 0.70:
        tips.append(f"MELODY PITCH TRACKING DRIFT: Vocal-band pYIN median pitch error is {pitch_mae_c:.0f} cents (contour r={melody_r:+.2f}). Strengthen the fundamental F0 and 2nd/3rd vocal harmonics at exact target melody MIDI frequencies so the sung melody stands clearly above chord voices.")
    if tgt_key_r < 0.65:
        tips.append(f"HARMONIC KEY ADHERENCE WEAK: Detected key '{best_key}' (r={best_r:.2f}), target '{it['key']}' correlation is only {tgt_key_r:.2f}. Reinforce tonic/dominant bass roots and diatonic chord tones in {it['key']}.")
    if abs(est_bpm - it["bpm"]) > 8.0 and abs(est_bpm - it["bpm"]*2) > 12.0:
        tips.append(f"RHYTHMIC PULSE DRIFT: Estimated BPM is {est_bpm} vs target {it['bpm']} BPM (autocorr={rhythm_ac:.2f}). Align kick/bass/pluck onsets tightly to the exact {it['bpm']} BPM grid.")
    if sibilant_db < voc_formant_db - 22.0:
        tips.append(f"HIGH-FREQUENCY CONSONANTS WEAK: 3.8-7.5 kHz band is {voc_formant_db - sibilant_db:.1f} dB below vocal formants. Boost unvoiced fricatives (/s, sh, f/) and bright air/cymbal detail cleanly.")

    # Composite Non-LLM Score (0-100): 45% Lyric Intelligibility + 25% Vocal Melody Pitch + 15% Key Adherence + 15% Vocal-Pocket/Tonality
    s_lyr = 0.5 * word_recall + 0.5 * char_sim
    s_mel = max(0.0, min(1.0, 0.5 * max(0.0, melody_r) + 0.5 * max(0.0, 1.0 - pitch_mae_c / 300.0)))
    s_key = max(0.0, min(1.0, (tgt_key_r + 0.2) / 1.0))
    s_mix = max(0.0, min(1.0, 0.5 * tonality + 0.5 * max(0.0, min(1.0, (vocal_pocket_contrast_db + 2.0) / 10.0))))
    composite = round(100.0 * (0.45 * s_lyr + 0.25 * s_mel + 0.15 * s_key + 0.15 * s_mix), 1)

    out[it["uid"]] = {
        "whisper_text": hyp_txt,
        "target_lyrics": it["lyrics"],
        "wer": round(wer, 3),
        "word_acc": round(word_acc, 3),
        "word_recall": round(word_recall, 3),
        "char_sim": round(char_sim, 3),
        "missed_words": missed_words,
        "avg_logprob": avg_lp,
        "no_speech_prob": no_sp,
        "detected_key": best_key,
        "detected_key_r": round(best_r, 3),
        "second_best_key": second_key,
        "second_best_key_r": round(second_r, 3),
        "top2_key_margin": top2_key_margin,
        "target_key": it["key"],
        "target_key_r": round(tgt_key_r, 3),
        "est_bpm": est_bpm,
        "target_bpm": it["bpm"],
        "rhythm_autocorr": rhythm_ac,
        "tonality": round(tonality, 3),
        "vocal_pitch_mae_cents": pitch_mae_c,
        "vocal_melody_corr_r": melody_r,
        "vocal_pocket_contrast_db": vocal_pocket_contrast_db,
        "dynamic_range_db": dyn_db,
        "composite_score_100": composite,
        "non_llm_feedback": "\n".join(f"- {x}" for x in tips),
    }

print("JSON_START")
print(json.dumps(out, ensure_ascii=False))
