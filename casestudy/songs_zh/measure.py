
import collections, difflib, json, os, re, sys
import librosa
import numpy as np
import torch
import whisper
from scipy.signal import stft

torch.set_num_threads(32)

# Common Traditional -> Simplified map so Whisper script variation doesn't penalize valid Mandarin
T2S = str.maketrans({
    "風": "风", "夢": "梦", "來": "来", "燈": "灯", "閃": "闪", "爍": "烁",
    "點": "点", "聽": "听", "聲": "声", "開": "开", "門": "门", "長": "长",
    "雲": "云", "藍": "蓝", "輕": "轻", "過": "过", "歸": "归", "鄉": "乡",
    "這": "这", "裡": "里", "時": "时", "間": "间", "愛": "爱", "會": "会",
    "遠": "远", "無": "无", "雙": "双", "葉": "叶", "飛": "飞", "歲": "岁",
    "滿": "满", "總": "总", "見": "见", "萬": "万", "響": "响", "東": "东",
    "還": "还", "從": "从", "頭": "头", "淚": "泪", "靜": "静", "畫": "画",
})

def norm_zh(s):
    s = (s or "").translate(T2S)
    return [ch for ch in s if "\u4e00" <= ch <= "\u9fff"]

def levenshtein(a, b):
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(0 if a[i-1]==b[j-1] else 1))
    return dp[n][m]

man = json.load(open(sys.argv[1], encoding="utf-8"))
model = whisper.load_model("large-v3", device="cpu")
note_names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
maj_prof = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
min_prof = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

out = {}
for it in man:
    wav, sr = librosa.load(it["remote_wav"], sr=16000, mono=True)
    # 1. Whisper ASR on full mixed 12.0s song (pure language="zh", no prompt bias)
    w_res = model.transcribe(
        it["remote_wav"],
        language="zh",
        fp16=False,
        condition_on_previous_text=False,
    )
    hyp_txt = (w_res.get("text") or "").strip().translate(T2S)
    segs = w_res.get("segments") or []
    avg_lp = round(float(np.mean([s.get("avg_logprob", -2.0) for s in segs])), 3) if segs else -2.0
    no_sp = round(float(np.mean([s.get("no_speech_prob", 1.0) for s in segs])), 3) if segs else 1.0

    # Also run phrase-windowed Whisper purely as diagnostic detail
    phrase_diags = []
    for p_idx, ph in enumerate(it["phrases"]):
        i0 = max(0, int((ph["t_start"] - 0.15) * sr))
        i1 = min(len(wav), int((ph["t_end"] + 0.15) * sr))
        pw = wav[i0:i1].astype(np.float32)
        pr = model.transcribe(pw, language="zh", fp16=False, condition_on_previous_text=False)
        ptxt = (pr.get("text") or "").strip().translate(T2S)
        phrase_diags.append({"phrase_idx": p_idx + 1, "target": ph["text"], "whisper": ptxt})

    ref_c = norm_zh(it["lyrics"])
    hyp_c = norm_zh(hyp_txt)
    cer = levenshtein(ref_c, hyp_c) / max(len(ref_c), 1)
    char_acc = max(0.0, 1.0 - cer)
    char_sim = difflib.SequenceMatcher(None, "".join(ref_c), "".join(hyp_c)).ratio()

    # Multiset character recall
    hyp_cnt = collections.Counter(hyp_c)
    matched_c = []
    missed_c = []
    for ch in ref_c:
        if hyp_cnt[ch] > 0:
            matched_c.append(ch)
            hyp_cnt[ch] -= 1
        else:
            missed_c.append(ch)
    char_recall = len(matched_c) / max(len(ref_c), 1)

    # 2. Spectral / Key / Tempo / Vocal-Pocket DSP analysis
    f, t, Z = stft(wav, fs=sr, window="hann", nperseg=2048, noverlap=2048-256, nfft=2048)
    P = np.abs(Z)**2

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

    m_ton = (f >= 60.0) & (f <= 3500.0)
    Pt = P[m_ton] + 1e-12
    tonality = float(1.0 - np.median(np.exp(np.mean(np.log(Pt), axis=0)) / np.mean(Pt, axis=0)))

    flux = np.maximum(0.0, np.diff(np.log1p(P), axis=1)).sum(axis=0)
    flux -= flux.mean()
    ac = np.correlate(flux, flux, mode="full")[len(flux)-1:]
    ac /= (ac[0] + 1e-12)
    fps = sr / 256.0
    lmin, lmax = int(round(fps * 60.0 / 150.0)), int(round(fps * 60.0 / 65.0))
    blag = lmin + int(np.argmax(ac[lmin:lmax+1]))
    est_bpm = round(60.0 * fps / blag, 1)
    rhythm_ac = round(float(np.max(ac[lmin:lmax+1])), 3)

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
    sibilant_db = band_db(3800, 7500, voc_mask_t)

    # Vocal melody pYIN tracking + per-syllable table
    wav_hp = librosa.effects.preemphasis(wav, coef=0.5)
    f0, voiced_flag, _ = librosa.pyin(wav_hp, fmin=185.0, fmax=620.0, sr=sr, hop_length=256)
    t_f0 = librosa.times_like(f0, sr=sr, hop_length=256)
    phrase_pitch_errs = []
    contour_rs = []
    syllable_pitch_log = []
    for p_idx, ph in enumerate(it["phrases"]):
        notes = ph["notes_midi"]
        chars = list(ph["text"])
        n_seg = len(notes)
        dt = (ph["t_end"] - ph["t_start"]) / n_seg
        obs_midi = []
        for idx_n, tgt_m in enumerate(notes):
            ts, te = ph["t_start"] + idx_n * dt, ph["t_start"] + (idx_n + 1) * dt
            m_t = (t_f0 >= ts + 0.05) & (t_f0 <= te - 0.05) & np.isfinite(f0)
            ch_lbl = chars[idx_n] if idx_n < len(chars) else f"n{idx_n}"
            if np.any(m_t):
                med_m = float(np.median(librosa.hz_to_midi(f0[m_t])))
                err_c = abs(med_m - tgt_m) * 100.0
                obs_midi.append(med_m)
                phrase_pitch_errs.append(err_c)
                syllable_pitch_log.append(f"{ch_lbl}({ts:.2f}-{te:.2f}s): obs={med_m:.2f} vs tgt={tgt_m} ({err_c:.0f}c)")
            else:
                obs_midi.append(np.nan)
                syllable_pitch_log.append(f"{ch_lbl}({ts:.2f}-{te:.2f}s): UNVOICED vs tgt={tgt_m}")
        valid_pairs = [(o, e) for o, e in zip(obs_midi, notes) if np.isfinite(o)]
        if len(valid_pairs) >= 3 and np.std([x[0] for x in valid_pairs]) > 1e-4 and np.std([x[1] for x in valid_pairs]) > 1e-4:
            contour_rs.append(float(np.corrcoef([x[0] for x in valid_pairs], [x[1] for x in valid_pairs])[0, 1]))
    pitch_mae_c = round(float(np.median(phrase_pitch_errs)), 1) if phrase_pitch_errs else 999.0
    melody_r = round(float(np.mean(contour_rs)), 3) if contour_rs else 0.0

    rms_db = 20.0 * np.log10(np.sqrt(np.mean(P, axis=0) + 1e-12) + 1e-12)
    dyn_db = round(float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10)), 1)

    tips = []
    if char_recall < 0.90 or cer > 0.15:
        tips.append(
            f"MANDARIN LYRIC INTELLIGIBILITY NEEDS BOOST: Full-mix Whisper-zh transcribed '{hyp_txt}' vs target '{it['lyrics']}' "
            f"(char recall {100*char_recall:.0f}%, CER {100*cer:.0f}%, missed chars: {missed_c}; phrase-isolated Whisper: {phrase_diags}). "
            "Sharpen F1/F2/F3 formant bandwidths (~55-105 Hz) with stronger peak-to-valley contrast, carve crisp 30-55 ms Mandarin initial consonants "
            "(retroflex /zh, ch, sh/ 2.2-4.2 kHz, palatal /x, q/ 3.2-6.0 kHz, alveolar /z, s/ 4.5-7.5 kHz, labiodental /f/, clear /m, n, l/ murmurs, "
            "stop bursts for /g, d, h/), and add subtle Mandarin lexical-tone onset/contour cues while keeping vowel centers locked to target MIDI pitches."
        )
    else:
        tips.append(
            f"MANDARIN LYRIC INTELLIGIBILITY STRONG: Full-mix Whisper-zh transcribed '{hyp_txt}' "
            f"(char recall {100*char_recall:.0f}%, CER {100*cer:.0f}%, missed: {missed_c}; phrase-isolated: {phrase_diags}). "
            "Keep every recognized character rock-solid while polishing any remaining missed/substituted character."
        )
    if vocal_pocket_contrast_db < 6.0:
        tips.append(
            f"VOCAL MASKING: Vocal-band (600-3200 Hz) contrast vs instrumental intro/outro is {vocal_pocket_contrast_db:+.1f} dB. "
            "Duck accompaniment harmonics in 600-3400 Hz by an additional 6-10 dB during sung phrases while keeping bass (55-220 Hz) rich."
        )
    if pitch_mae_c > 50.0 or melody_r < 0.85:
        tips.append(
            f"MELODY PITCH TRACKING: pYIN median error is {pitch_mae_c:.0f} cents (contour r={melody_r:+.3f}). "
            f"Per-syllable pitch log: {'; '.join(syllable_pitch_log)}. "
            "Align each syllable's vowel nucleus precisely within its target time slice and reinforce vocal F0 + 2nd/3rd harmonics at exact target MIDI frequencies."
        )
    if best_key.lower() != it["key"].lower() or tgt_key_r < 0.72:
        tips.append(
            f"HARMONIC KEY ADHERENCE: Detected key '{best_key}' (r={best_r:.2f}, margin={top2_key_margin:.2f}) vs target '{it['key']}' (r={tgt_key_r:.2f}). "
            f"Reinforce tonic/dominant bass roots and chord voicings in {it['key']}."
        )
    if abs(est_bpm - it["bpm"]) > 4.0 and abs(est_bpm - it["bpm"]*2) > 8.0:
        tips.append(
            f"RHYTHMIC PULSE DRIFT: Estimated BPM is {est_bpm} vs target {it['bpm']} BPM (autocorr={rhythm_ac:.2f}). "
            f"Tighten drum/bass/pluck attack transients cleanly onto the exact {it['bpm']} BPM beat grid (beat period = {60.0/it['bpm']:.4f} s)."
        )
    if sibilant_db < voc_formant_db - 22.0:
        tips.append(
            f"HIGH-FREQUENCY CONSONANTS WEAK: 3.8-7.5 kHz band is {voc_formant_db - sibilant_db:.1f} dB below vocal formants. "
            "Boost Mandarin fricatives (/x, q, sh, ch, z, s, f/) and bright air/percussion shimmer."
        )

    s_lyr = 0.5 * char_recall + 0.5 * char_sim
    s_mel = max(0.0, min(1.0, 0.5 * max(0.0, melody_r) + 0.5 * max(0.0, 1.0 - pitch_mae_c / 300.0)))
    s_key = max(0.0, min(1.0, (tgt_key_r + 0.2) / 1.0))
    s_mix = max(0.0, min(1.0, 0.5 * tonality + 0.5 * max(0.0, min(1.0, (vocal_pocket_contrast_db + 2.0) / 10.0))))
    composite = round(100.0 * (0.45 * s_lyr + 0.25 * s_mel + 0.15 * s_key + 0.15 * s_mix), 1)

    out[it["uid"]] = {
        "whisper_text": hyp_txt,
        "phrase_whispers": phrase_diags,
        "target_lyrics": it["lyrics"],
        "cer": round(cer, 3),
        "char_acc": round(char_acc, 3),
        "char_recall": round(char_recall, 3),
        "char_sim": round(char_sim, 3),
        "missed_chars": missed_c,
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
        "syllable_pitch_log": syllable_pitch_log,
        "vocal_pocket_contrast_db": vocal_pocket_contrast_db,
        "dynamic_range_db": dyn_db,
        "composite_score_100": composite,
        "non_llm_feedback": "\n".join(f"- {x}" for x in tips),
    }

print("JSON_START")
print(json.dumps(out, ensure_ascii=False))
