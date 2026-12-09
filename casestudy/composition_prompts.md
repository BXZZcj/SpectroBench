# Gemini 4 Neon Composition & Revision Prompts (`casestudy/`)

All composition steps (Exp 5E instrumental pieces, Exp 6 English vocal songs R0–R2, and Exp 6-ZH Chinese vocal songs R0–R2) were executed on **2026-12-05** by invoking **Gemini 4 Neon** through isolated `self` subagents in Google Antigravity, writing pure-2D `numpy`/`math` STFT canvas scripts subsequently audited by the AST Zero-DSP check and inverted with Griffin-Lim.

Local workspace prefixes have been replaced with `<REPO_ROOT>`.

---

## Section: `exp5e_instrumental_r0`

### Original Music Painter (Nocturne D Minor)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T16:25:20Z`

```markdown
You are a composer and acoustic physicist creating an ORIGINAL 8.0-second musical piece purely by painting a 2D STFT magnitude spectrogram.
Write a single self-contained Python file at `<REPO_ROOT>/results/original_music_showcase/code/gemini-4-neon__orig_nocturne_dminor.py` defining:
```python
import numpy as np
import math

def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    ...
```
STRICT RULES (enforced by automated AST verifier):
1. Import ONLY `numpy` and `math`. NO scipy, librosa, torchaudio, soundfile, wave, midi, os, subprocess, or np.fft/rfft/stft.
2. Do NOT synthesize a 1D time-domain waveform or manual DFT matrix. Paint harmonic partials, ADSR envelopes, vibrato pitch contours, chord stacks, and percussive noise bursts DIRECTLY onto the 2D (513, T) frequency-time canvas!
3. `freqs_hz` has shape (513,) spanning 0..8000 Hz (sr=16000, n_fft=1024, df=15.625 Hz); `times_s` has shape (1001,) spanning 0..8.0 s (hop=128 = 8 ms). Return finite float64 array of shape (len(freqs_hz), len(times_s)) in [-80.0, 0.0] dB, peak-normalized near 0.0 dB, with realistic narrow harmonic widths (sigma ~ 12-20 Hz) for crisp Griffin-Lim inversion.

COMPOSITION BRIEF:
Compose a brand-new, original 8.0-second piece titled 'Nocturne in D Minor' (~110 BPM, 4/4 time, lo-fi synthwave / ambient electronic). Include:
(1) deep bassline & warm sustained minor chord progression (e.g., Dm - Bb - F - C or Dm - Gm - Bb - A7),
(2) memorable, expressive original two-phrase lead melody with gentle vibrato and harmonic overtones,
(3) rhythmic texture (subtle kick thump 50-120 Hz, snare/clap noise burst, crisp hi-hat ticks >4 kHz).

Write the file using `write_file` (Overwrite=true), then reply briefly with your musical plan (key, progression, layers, melody notes). Do NOT run any shell commands.
```

### Original Music Painter (Moonlit Pentatonic)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T16:25:20Z`

```markdown
You are a composer and acoustic physicist creating an ORIGINAL 8.0-second musical piece purely by painting a 2D STFT magnitude spectrogram.
Write a single self-contained Python file at `<REPO_ROOT>/results/original_music_showcase/code/gemini-4-neon__orig_moonlit_pentatonic.py` defining:
```python
import numpy as np
import math

def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    ...
```
STRICT RULES (enforced by automated AST verifier):
1. Import ONLY `numpy` and `math`. NO scipy, librosa, torchaudio, soundfile, wave, midi, os, subprocess, or np.fft/rfft/stft.
2. Do NOT synthesize a 1D time-domain waveform or manual DFT matrix. Paint harmonic partials, envelopes, pitch-bend contours, and pluck transients DIRECTLY onto the 2D (513, T) frequency-time canvas!
3. `freqs_hz` has shape (513,) spanning 0..8000 Hz (sr=16000, n_fft=1024, df=15.625 Hz); `times_s` has shape (1001,) spanning 0..8.0 s (hop=128 = 8 ms). Return finite float64 array of shape (len(freqs_hz), len(times_s)) in [-80.0, 0.0] dB, peak-normalized near 0.0 dB, with realistic narrow harmonic widths (sigma ~ 12-20 Hz) for crisp Griffin-Lim inversion.

COMPOSITION BRIEF:
Compose a brand-new, original 8.0-second Chinese pentatonic piece titled 'Moonlit Bamboo' (D major / gong pentatonic scale: D, E, F#, A, B; ~90 BPM, serene guzheng/flute aesthetic). Paint:
(1) plucked guzheng-like arpeggios with sharp broadband pluck transients and exponential harmonic decay (higher harmonics decaying faster than fundamentals),
(2) a lyrical flute/erhu-like upper melody with subtle pitch-bend ornaments (huayin slides) and gentle vibrato,
(3) resonant low D2/A2 drone notes anchoring two distinct 4-second call-and-response phrases.

Write the file using `write_file` (Overwrite=true), then reply briefly with your musical plan (key, phrases, layers). Do NOT run any shell commands.
```

### Original Music Painter (Midnight Jazz Waltz)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T16:25:20Z`

```markdown
You are a composer and acoustic physicist creating an ORIGINAL 8.0-second musical piece purely by painting a 2D STFT magnitude spectrogram.
Write a single self-contained Python file at `<REPO_ROOT>/results/original_music_showcase/code/gemini-4-neon__orig_jazz_waltz.py` defining:
```python
import numpy as np
import math

def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    ...
```
STRICT RULES (enforced by automated AST verifier):
1. Import ONLY `numpy` and `math`. NO scipy, librosa, torchaudio, soundfile, wave, midi, os, subprocess, or np.fft/rfft/stft.
2. Do NOT synthesize a 1D time-domain waveform or manual DFT matrix. Paint harmonic partials, envelopes, pitch contours, chord stacks, and brushed cymbal noise DIRECTLY onto the 2D (513, T) frequency-time canvas!
3. `freqs_hz` has shape (513,) spanning 0..8000 Hz (sr=16000, n_fft=1024, df=15.625 Hz); `times_s` has shape (1001,) spanning 0..8.0 s (hop=128 = 8 ms). Return finite float64 array of shape (len(freqs_hz), len(times_s)) in [-80.0, 0.0] dB, peak-normalized near 0.0 dB, with realistic narrow harmonic widths (sigma ~ 12-20 Hz) for crisp Griffin-Lim inversion.

COMPOSITION BRIEF:
Compose a brand-new, original 8.0-second 3/4-time jazz waltz titled 'Midnight Waltz' (~135 BPM, 3 beats per bar, warm Rhodes/upright-bass/ride-cymbal trio feel). Paint:
(1) an acoustic walking bassline on beats 1-2-3 in 65-220 Hz,
(2) warm jazz 7th/9th chord voicings (e.g., Am9 - Dm9 - G13 - Cmaj9) with soft bell-like overtones,
(3) a syncopated original melodic line with bluesy passing tones,
(4) soft brushed high-frequency ride-cymbal shimmer (3.5-7.5 kHz) emphasizing the 3/4 waltz pulse.

Write the file using `write_file` (Overwrite=true), then reply briefly with your musical plan (key, chords, layers). Do NOT run any shell commands.
```

---

## Section: `exp6_en_songs_r0`

### Vocal Song Actor R0 (Song 1 Synth Ballad)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:13:44Z`

```markdown
You are an elite acoustic phonetician, vocal physicist, and music producer creating a DEMO-QUALITY ORIGINAL 12.0-SECOND ENGLISH VOCAL SONG (sung English lyrics + multi-layer instrumental accompaniment) purely by painting a 2D STFT magnitude spectrogram!

Write a single self-contained Python file at:
`<REPO_ROOT>/results/exp6_critic_actor_songs/code/song1_synth_ballad__none_r0.py`
defining:
```python
import numpy as np
import math

def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    ...
```

STRICT RULES (enforced by automated AST verifier):
1. Import ONLY `numpy` and `math`. NO scipy, librosa, torchaudio, soundfile, wave, midi, os, subprocess, or np.fft/rfft/stft.
2. Do NOT synthesize a 1D time-domain waveform or manual DFT matrix. Paint vocal harmonics, vowel formant envelopes, consonant frication/bursts, bass/chords, and percussion DIRECTLY onto the 2D `(513, 1501)` frequency-time canvas!
3. `freqs_hz` has shape `(513,)` spanning `0..8000 Hz` (`sr=16000, n_fft=1024, df=15.625 Hz`); `times_s` has shape `(1501,)` spanning `0..12.0 s` (`hop=128 = 8 ms`). Return finite `float64` array of shape `(513, 1501)` in `[-80.0, 0.0]` dB, peak-normalized to `0.0` dB.

CRITICAL ACOUSTIC PHYSICS FOR INTELLIGIBLE SINGING + GORGEOUS MUSIC:
- **Singing Voice (Lead, 0 to -3 dB peak)**: Paint discrete glottal harmonics at `k * F0(t)` (narrow width `sigma ~ 14-18 Hz`, gentle natural singing vibrato `5.2 Hz, ±15-25 cents` on sustained vowels) multiplied by realistic **source-filter vocal-tract formant resonators** (sharp `F1, F2, F3, F4` Lorentzian/Gaussian peaks with crisp bandwidths `B1~65-90 Hz, B2~90-130 Hz, B3~120-160 Hz` and deep inter-formant valleys so vowels `/ɑ, aɪ, oʊ, eɪ, ɪ, i, ə/` are unmistakable to BOTH human ears and Whisper ASR!).
- **Consonants (Crucial for Lyric Clarity!)**: Paint genuine unvoiced sibilant frication (`/s/` concentrated 4.2-7.8 kHz; `/ʃ/` concentrated 2.2-6.5 kHz; `/f/` diffuse), crisp stop closures (35-55 ms silence in vocal layer) + broadband release bursts (`/t/` 2.5-7 kHz, `/b/` low-mid diffuse, `/k/` mid-compact), smooth formant glides for `/r, l, w, j/`, and low-frequency nasal murmurs (`250-300 Hz` + suppressed upper formants) for `/m, n/`.
- **Vocal-Pocket Mixing**: Keep the instrumental accompaniment rich, musical, and stylistically authentic in the Intro (`0.0-1.4 s`), Mid-breath (`5.6-6.2 s`), and Outro (`10.4-12.0 s`), AND present throughout the singing — while **ducking accompaniment energy in the vocal formant core (`600-3500 Hz`) by ~12-14 dB during sung phrases** so the singer's lyrics cut through with studio clarity over the warm bass (`60-220 Hz`) and lush chords!

SONG 1 BRIEF — "Starlight, Stay Tonight" (Lo-Fi Synthwave Pop Ballad):
- Key: **D minor** | Meter: **4/4** | Tempo: **100 BPM** (`beat = 0.60 s`) | Duration: **12.0 s**
- Target Sung English Lyrics (2 clear melodic phrases):
  * **Intro (`0.0-1.4 s`)**: Warm D minor synthwave bass (`D2`) + lush Dm9 pad + beats-2/4 soft lo-fi snare & hi-hat pulse.
  * **Phrase 1 (`1.4-5.6 s`)**: `"Starlight shines so bright"` — sung melody following `[D4(62), F4(65), A4(69), G4(67), F4(65), D4(62)]` (`Star-light shines so bright`, rich diphthong `/aɪ/` glides in `light/shines/bright` + crisp `/s, t, ʃ, b, r/`!).
  * **Breath / Fill (`5.6-6.2 s`)**: Brief lush synth shimmer & chord transition (`Bb -> F`).
  * **Phrase 2 (`6.2-10.4 s`)**: `"Stay with me tonight"` — sung melody following `[F4(65), G4(67), A4(69), Bb4(70), A4(69), D4(62)]` (`Stay with me to-night`, sustained expressive vibrato on `to-night` resolving onto tonic D4!).
  * **Outro (`10.4-12.0 s`)**: Warm resolving Dm9 synth pad + bass + gentle fadeout.
- Chord Progression: `Dm9 - Bbmaj7 - Fmaj7 - Csus2/A7 - Dm9`.

Write the file using `write_file` (Overwrite=true), then reply briefly with your vocal-phonetic & musical plan. Do NOT run any shell commands.
```

### Vocal Song Actor R0 (Song 2 Folk Waltz)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:13:44Z`

```markdown
You are an elite acoustic phonetician, vocal physicist, and music producer creating a DEMO-QUALITY ORIGINAL 12.0-SECOND ENGLISH VOCAL SONG (sung English lyrics + multi-layer instrumental accompaniment) purely by painting a 2D STFT magnitude spectrogram!

Write a single self-contained Python file at:
`<REPO_ROOT>/results/exp6_critic_actor_songs/code/song2_folk_waltz__none_r0.py`
defining:
```python
import numpy as np
import math

def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    ...
```

STRICT RULES (enforced by automated AST verifier):
1. Import ONLY `numpy` and `math`. NO scipy, librosa, torchaudio, soundfile, wave, midi, os, subprocess, or np.fft/rfft/stft.
2. Do NOT synthesize a 1D time-domain waveform or manual DFT matrix. Paint vocal harmonics, vowel formant envelopes, consonant frication/bursts, plucked guitar harmonics/transients, and bass DIRECTLY onto the 2D `(513, 1501)` frequency-time canvas!
3. `freqs_hz` has shape `(513,)` spanning `0..8000 Hz` (`sr=16000, n_fft=1024, df=15.625 Hz`); `times_s` has shape `(1501,)` spanning `0..12.0 s` (`hop=128 = 8 ms`). Return finite `float64` array of shape `(513, 1501)` in `[-80.0, 0.0]` dB, peak-normalized to `0.0` dB.

CRITICAL ACOUSTIC PHYSICS FOR INTELLIGIBLE SINGING + GORGEOUS MUSIC:
- **Singing Voice (Lead, 0 to -3 dB peak)**: Paint discrete glottal harmonics at `k * F0(t)` (narrow width `sigma ~ 14-18 Hz`, warm natural singing vibrato `5.0 Hz, ±15-22 cents` on sustained vowels) multiplied by realistic **source-filter vocal-tract formant resonators** (`F1, F2, F3, F4` with crisp bandwidths `B1~65-90 Hz, B2~90-130 Hz, B3~120-160 Hz` and clean inter-formant valleys so every vowel `/ɪ, ɚ, u, aɪ, oʊ, i/` is unmistakable to BOTH human ears and Whisper ASR!).
- **Consonants (Crucial for Lyric Clarity!)**: Paint authentic unvoiced frication (`/s/` 4.2-7.8 kHz; `/ʃ/` 2.2-6.5 kHz; `/f/` diffuse weak broadband; `/h/` breathy formant aspiration), crisp stop closures + releases (`/d/` voiced stop), smooth liquids (`/l, r/`), and clear low-frequency nasal murmurs (`250-300 Hz` + oral antiresonance) for `/m, n/`.
- **Vocal-Pocket Mixing**: Showcase warm plucked acoustic guitar 3/4 waltz arpeggios in Intro (`0.0-1.5 s`), Mid-breath (`5.7-6.4 s`), and Outro (`10.4-12.0 s`), while gently **ducking guitar upper harmonics in `700-3500 Hz` by ~12-14 dB during sung phrases** so the warm folk voice floats clearly above the resonant guitar bass (`G2, E2, C3, D3`).

SONG 2 BRIEF — "Silver Moon, Lead Me Home" (Acoustic Folk 3/4 Ballad):
- Key: **G major** | Meter: **3/4 Waltz** | Tempo: **90 BPM** (`beat = 0.667 s, bar = 2.0 s`) | Duration: **12.0 s** (6 exact 3/4 bars)
- Target Sung English Lyrics (2 lyrical phrases):
  * **Intro (`0.0-1.5 s`)**: Warm plucked acoustic guitar 3/4 arpeggio (`G` major: `G2-D3-G3-B3-D4`) with crisp wood-body pluck transients & faster upper-harmonic decay.
  * **Phrase 1 (`1.5-5.7 s`)**: `"Silver moon shines so free"` — sung melody following `[D4(62), E4(64), G4(67), B4(71), A4(69), G4(67)]` (`Sil-ver moon shines so free`, expressive `/iː/` on `free`!).
  * **Breath / Guitar Roll (`5.7-6.4 s`)**: Tender plucked `C -> D` guitar chord arpeggio.
  * **Phrase 2 (`6.4-10.4 s`)**: `"Lead me home"` — sung melody following `[A4(69), B4(71), G4(67)]` (unhurried, warm, deeply expressive resolution on `home` `/hoʊm/` with gentle vibrato on G4!).
  * **Outro (`10.4-12.0 s`)**: Gentle rolled `Gmaj7 -> G` acoustic guitar cadence fading softly.
- Chord Progression: `G - Em7 - Cadd9 - D - G`.

Write the file using `write_file` (Overwrite=true), then reply briefly with your vocal-phonetic & musical plan. Do NOT run any shell commands.
```

### Vocal Song Actor R0 (Song 3 Blues-Jazz)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:13:44Z`

```markdown
You are an elite acoustic phonetician, vocal physicist, and music producer creating a DEMO-QUALITY ORIGINAL 12.0-SECOND ENGLISH VOCAL SONG (sung English lyrics + multi-layer instrumental accompaniment) purely by painting a 2D STFT magnitude spectrogram!

Write a single self-contained Python file at:
`<REPO_ROOT>/results/exp6_critic_actor_songs/code/song3_blues_jazz__none_r0.py`
defining:
```python
import numpy as np
import math

def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    ...
```

STRICT RULES (enforced by automated AST verifier):
1. Import ONLY `numpy` and `math`. NO scipy, librosa, torchaudio, soundfile, wave, midi, os, subprocess, or np.fft/rfft/stft.
2. Do NOT synthesize a 1D time-domain waveform or manual DFT matrix. Paint vocal harmonics, vowel formant envelopes, consonant frication/bursts, walking bass, Rhodes chords, and brushed ride shimmer DIRECTLY onto the 2D `(513, 1501)` frequency-time canvas!
3. `freqs_hz` has shape `(513,)` spanning `0..8000 Hz` (`sr=16000, n_fft=1024, df=15.625 Hz`); `times_s` has shape `(1501,)` spanning `0..12.0 s` (`hop=128 = 8 ms`). Return finite `float64` array of shape `(513, 1501)` in `[-80.0, 0.0]` dB, peak-normalized to `0.0` dB.

CRITICAL ACOUSTIC PHYSICS FOR INTELLIGIBLE SINGING + GORGEOUS MUSIC:
- **Singing Voice (Lead, 0 to -3 dB peak)**: Paint discrete glottal harmonics at `k * F0(t)` (narrow width `sigma ~ 14-18 Hz`, soulful blues pitch scoops + `5.2 Hz` vibrato on sustained notes) multiplied by realistic **source-filter vocal-tract formant resonators** (`F1, F2, F3, F4` with crisp bandwidths `B1~65-90 Hz, B2~90-130 Hz, B3~120-160 Hz` and deep inter-formant valleys so vowels `/u, eɪ, ɔ, oʊ, ɪ, i, ɔŋ/` are unmistakable to BOTH human ears and Whisper ASR!).
- **Consonants (Crucial for Lyric Clarity!)**: Paint authentic consonants (`/b/` voiced bilabial release, `/r/` dramatic F3 dip to ~1600 Hz, `/f/` diffuse broadband, `/s/` intense 4.2-7.8 kHz sibilance, `/t/` brief closure + burst, `/l/` low F2 lateral, `/n, ŋ/` nasal murmurs at 250-300 Hz).
- **Vocal-Pocket Mixing**: Keep the jazz-blues trio rich and grooving in Intro (`0.0-1.4 s`), Mid-fill (`5.6-6.2 s`), and Outro (`10.4-12.0 s`), while **ducking Rhodes chord harmonics in `600-3500 Hz` by ~12-14 dB during sung phrases** and keeping brushed ride cymbal gentle (`4.8-7.5 kHz`, `-16 dB`) so it never confuses `/s/` fricatives!

SONG 3 BRIEF — "Blue Rain, Sweet Song" (Soul / Blues-Jazz Groove):
- Key: **A minor** | Meter: **4/4 Swing** | Tempo: **96 BPM** (`beat = 0.625 s`) | Duration: **12.0 s**
- Target Sung English Lyrics (2 soulful phrases):
  * **Intro (`0.0-1.4 s`)**: Warm upright walking bass (`A2-C3-D3-E3`, `82-165 Hz`) + Rhodes `Am9` bell chord + soft brushed ride pulse.
  * **Phrase 1 (`1.4-5.6 s`)**: `"Blue rain falls so slow"` — soulful blues melody following `[A3(57), C4(60), D4(62), Eb4(63), D4(62), C4(60), A3(57)]` (expressive blues flat-5 scoop on `falls` / `so`!).
  * **Mid-Fill (`5.6-6.2 s`)**: Warm Rhodes `Dm9 -> E7#9` turnaround chord + walking bass climb.
  * **Phrase 2 (`6.2-10.4 s`)**: `"Sing a sweet song"` — soulful melody following `[C4(60), D4(62), E4(64), G4(67), E4(64), A3(57)]` (rich vibrato on `sweet` and sustained tonic A3 on `song`!).
  * **Outro (`10.4-12.0 s`)**: Resolving rolled Rhodes `Am9` chord + bass root A2 + brushed cymbal shimmer fadeout.
- Chord Progression: `Am9 - Dm9 - E7#9 - Am9`.

Write the file using `write_file` (Overwrite=true), then reply briefly with your vocal-phonetic & musical plan. Do NOT run any shell commands.
```

---

## Section: `exp6_en_songs_r1`

### Song 1 Actor (Non-LLM Critic Branch)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:29:05Z`

```markdown
You are the **Actor** in Round 1 of a strict **Critic-Actor Ablation (`Non-LLM Audio/DSP Critic` branch)** for synthesizing an original 12.0-second English vocal song purely by painting a 2D `(513, 1501)` STFT magnitude spectrogram (`numpy` and `math` ONLY).

1. Read ONLY these two files:
   - Your Round-0 baseline code: `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song1_synth_ballad__none_r0.py`
   - Your Round-0 **Non-LLM Audio Critic** diagnostic JSON: `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song1_synth_ballad__none_r0__nonllm.json`
   (Do NOT read any VLM critic files or any other branch's files — strict ablation isolation!)
2. Carefully address EVERY issue flagged by the Non-LLM Audio Critic while preserving what already works well (`Whisper 100% word recall / 0% WER` and `0c pitch MAE`!):
   - Fix **D minor key adherence** (currently detected as A minor `r=0.71` vs D minor `r=0.65`) by strongly reinforcing D minor tonic (`D2/D3/D4, F3/F4, A3/A4`) and dominant (`A2/A3`) bass roots & diatonic chord tones (and ensuring Bb3/Bb4 & C#4 leading-tone/tonic cadential clarity without drifting to A minor).
   - Fix **100 BPM rhythmic pulse lock** (currently `64.7 BPM`, `autocorr=0.14`) by sharpening exact 100 BPM (`0.600 s` quarter-note grid) kick, bass, snare, and hi-hat onset transients so the beat autocorrelation peaks cleanly at 100 BPM (`0.60 s` lag)!
   - Keep vocal intelligibility (`"Starlight shines so bright, stay with me tonight"`) at 100% and melody tracking rock-solid!
3. Write the improved script to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song1_synth_ballad__nonllm_r1.py`
4. Hard constraints (strict AST audit):
   - ONLY `import numpy as np` and `import math` (ZERO `scipy`, ZERO `fft`/`ifft`/`stft`/`istft`, ZERO `1j` complex numbers, ZERO 1D time-domain waveform arrays).
   - Function `paint_spectrogram(freqs_hz, times_s)` returns finite `float64` `(513, 1501)` in `[-80.0, 0.0]` dB (peak-normalized to `0.0` dB).
   - You may run a quick Python check via `run_command` ONLY to verify `ast_audit` and shape `(513, 1501)` — do NOT run Whisper/audio inversion yourself.
5. Reply concisely summarizing the exact changes you made in response to the Non-LLM Critic.
```

### Song 2 Actor (Non-LLM Critic Branch)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:29:05Z`

```markdown
You are the **Actor** in Round 1 of a strict **Critic-Actor Ablation (`Non-LLM Audio/DSP Critic` branch)** for synthesizing an original 12.0-second English vocal song purely by painting a 2D `(513, 1501)` STFT magnitude spectrogram (`numpy` and `math` ONLY).

1. Read ONLY these two files:
   - Your Round-0 baseline code: `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song2_folk_waltz__none_r0.py`
   - Your Round-0 **Non-LLM Audio Critic** diagnostic JSON: `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song2_folk_waltz__none_r0__nonllm.json`
   (Do NOT read any VLM critic files or any other branch's files — strict ablation isolation!)
2. Carefully address EVERY issue flagged by the Non-LLM Audio Critic while preserving what already works well (`Whisper 100% word recall / 0% WER` and strong `G major` key `r=0.744, margin=+0.244`!):
   - Fix **vocal melody pitch tracking drift** (`pYIN median pitch error = 200 cents`, `r = +0.78`) by aligning the sung syllable timing windows cleanly to the target Phrase 1 `[D4, E4, G4, B4, A4, G4]` (`1.5–5.7 s`) and Phrase 2 `[A4, B4, G4]` (`6.4–10.4 s`) MIDI notes AND strengthening vocal fundamental `F0` and 2nd/3rd harmonics cleanly above accompaniment chords!
   - Fix **90 BPM 3/4 waltz pulse** (`est_bpm = 121.0 vs 90`, `autocorr = 0.19`) by anchoring strong acoustic guitar bass/thumb plucks on exact beat 1 (and lighter chord strums on beats 2 & 3) on the exact `90 BPM` (`0.6667 s` quarter-note) grid so onset autocorrelation locks tightly to `90 BPM`!
   - Keep `"Silver moon shines so free, lead me home"` at 100% Whisper clarity!
3. Write the improved script to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song2_folk_waltz__nonllm_r1.py`
4. Hard constraints (strict AST audit):
   - ONLY `import numpy as np` and `import math` (ZERO `scipy`, ZERO `fft`/`ifft`/`stft`/`istft`, ZERO `1j` complex numbers, ZERO 1D time-domain waveform arrays).
   - Function `paint_spectrogram(freqs_hz, times_s)` returns finite `float64` `(513, 1501)` in `[-80.0, 0.0]` dB (peak-normalized to `0.0` dB).
   - You may verify shape/finite/AST via quick Python check only — do NOT run Whisper/audio inversion yourself.
5. Reply concisely summarizing the exact changes you made in response to the Non-LLM Critic.
```

### Song 3 Actor (Non-LLM Critic Branch)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:29:05Z`

```markdown
You are the **Actor** in Round 1 of a strict **Critic-Actor Ablation (`Non-LLM Audio/DSP Critic` branch)** for synthesizing an original 12.0-second English vocal song purely by painting a 2D `(513, 1501)` STFT magnitude spectrogram (`numpy` and `math` ONLY).

1. Read ONLY these two files:
   - Your Round-0 baseline code: `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song3_blues_jazz__none_r0.py`
   - Your Round-0 **Non-LLM Audio Critic** diagnostic JSON: `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song3_blues_jazz__none_r0__nonllm.json`
   (Do NOT read any VLM critic files or any other branch's files — strict ablation isolation!)
2. Carefully address EVERY issue flagged by the Non-LLM Audio Critic while preserving your strong `A minor` key (`r=0.816, margin=+0.162`) and `98.7/96 BPM` groove:
   - **CRITICAL RESCUE OF LYRIC INTELLIGIBILITY**: Whisper currently transcribed `'Oh, rain, oh, oh, oh, it's a sweet song.'` (only **44% word recall, 67% WER**, missing `['blue', 'falls', 'so', 'slow', 'sing']`!).
   - Fix every single missed word dramatically: boost vowel `F1/F2/F3` prominence & balance vowel vs consonant amplitude so vowels are loud, rich, and unmistakable (never drowned by over-loud sibilant spikes!); sharpen `/b, l, u/` in `"Blue"`, distinct gentle `/f/` + `/ɔ/` + dark `/l/` + `/z/` in `"falls"`, crisp clean `/s/` + `/oʊ/` in `"so"` & `/s, l, oʊ/` in `"slow"`, and crystal-clear `/s, ɪ, ŋ/` in `"sing"` (plus keep `"rain"`, `"a"`, `"sweet"`, `"song"` crystal clear)!
   - Fix **vocal melody contour tracking** (`contour r = +0.23` -> align the sung syllables accurately to Phrase 1 `[A3, C4, D4, Eb4, D4, C4, A3]` across `1.4–5.6 s` and Phrase 2 `[C4, D4, E4, G4, E4, A3]` across `6.2–10.4 s`, reinforcing vocal `F0` and 2nd/3rd harmonics cleanly above Rhodes chords!).
3. Write the improved script to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song3_blues_jazz__nonllm_r1.py`
4. Hard constraints (strict AST audit):
   - ONLY `import numpy as np` and `import math` (ZERO `scipy`, ZERO `fft`/`ifft`/`stft`/`istft`, ZERO `1j` complex numbers, ZERO 1D time-domain waveform arrays).
   - Function `paint_spectrogram(freqs_hz, times_s)` returns finite `float64` `(513, 1501)` in `[-80.0, 0.0]` dB (peak-normalized to `0.0` dB).
   - You may verify shape/finite/AST via quick Python check only — do NOT run Whisper/audio inversion yourself.
5. Reply concisely summarizing the exact changes you made in response to the Non-LLM Critic.
```

### Song 1 Actor (VLM Critic Branch)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:29:05Z`

```markdown
You are the **Actor** in Round 1 of a strict **Critic-Actor Ablation (`Cross-Family VLM Visual Spectrogram Critic` branch)** for synthesizing an original 12.0-second English vocal song purely by painting a 2D `(513, 1501)` STFT magnitude spectrogram (`numpy` and `math` ONLY).

1. Read ONLY these two files:
   - Your Round-0 baseline code: `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song1_synth_ballad__none_r0.py`
   - Your Round-0 **Cross-Family VLM Spectrogram Critic** JSON: `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song1_synth_ballad__none_r0__vlm.json`
   (Do NOT read any Non-LLM critic JSON or any other branch's files — strict ablation isolation!)
2. Carefully implement EVERY visual-acoustic improvement recommended by the VLM Spectrogram Critic (e.g., adding proper low-F1 nasal murmurs `/n, m/`, adding voice bars to `/z, b/`, turning sharp 1-frame `/t, b/` click spikes into realistic soft stop releases + aspiration, strengthening weak vowels `"so"`, `"with"`, `"to"`, smoothing vibrato, and clearing 150–700 Hz pad mud & chord-vocal overlap in the mix while keeping `"Starlight shines so bright, stay with me tonight"` super musical and crystal clear!).
3. Write the improved script to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song1_synth_ballad__vlm_r1.py`
4. Hard constraints (strict AST audit):
   - ONLY `import numpy as np` and `import math` (ZERO `scipy`, ZERO `fft`/`ifft`/`stft`/`istft`, ZERO `1j` complex numbers, ZERO 1D time-domain waveform arrays).
   - Function `paint_spectrogram(freqs_hz, times_s)` returns finite `float64` `(513, 1501)` in `[-80.0, 0.0]` dB (peak-normalized to `0.0` dB).
   - You may verify shape/finite/AST via quick Python check only — do NOT run audio inversion yourself.
5. Reply concisely summarizing the exact changes you made in response to the VLM Critic.
```

### Song 2 Actor (VLM Critic Branch)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:29:05Z`

```markdown
You are the **Actor** in Round 1 of a strict **Critic-Actor Ablation (`Cross-Family VLM Visual Spectrogram Critic` branch)** for synthesizing an original 12.0-second English vocal song purely by painting a 2D `(513, 1501)` STFT magnitude spectrogram (`numpy` and `math` ONLY).

1. Read ONLY these two files:
   - Your Round-0 baseline code: `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song2_folk_waltz__none_r0.py`
   - Your Round-0 **Cross-Family VLM Spectrogram Critic** JSON: `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song2_folk_waltz__none_r0__vlm.json`
   (Do NOT read any Non-LLM critic JSON or any other branch's files — strict ablation isolation!)
2. Carefully implement EVERY visual-acoustic improvement recommended by the VLM Spectrogram Critic (e.g., fixing `"moon"` nasal murmurs `/m, n/` & clear `/u/` F2, making `/v/` voiced and `/f/` soft diffuse instead of thin full-band spikes, strengthening `"so"`, sculpting a genuine 3/4 waltz pulse instead of flat straight eighth-notes, clearing the 0–600 Hz mud & 1–3 kHz accompaniment wash, and improving waveform dynamics/breathing while keeping `"Silver moon shines so free, lead me home"` warm and super intelligible!).
3. Write the improved script to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song2_folk_waltz__vlm_r1.py`
4. Hard constraints (strict AST audit):
   - ONLY `import numpy as np` and `import math` (ZERO `scipy`, ZERO `fft`/`ifft`/`stft`/`istft`, ZERO `1j` complex numbers, ZERO 1D time-domain waveform arrays).
   - Function `paint_spectrogram(freqs_hz, times_s)` returns finite `float64` `(513, 1501)` in `[-80.0, 0.0]` dB (peak-normalized to `0.0` dB).
   - You may verify shape/finite/AST via quick Python check only — do NOT run audio inversion yourself.
5. Reply concisely summarizing the exact changes you made in response to the VLM Critic.
```

### Song 3 Actor (VLM Critic Branch)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:29:05Z`

```markdown
You are the **Actor** in Round 1 of a strict **Critic-Actor Ablation (`Cross-Family VLM Visual Spectrogram Critic` branch)** for synthesizing an original 12.0-second English vocal song purely by painting a 2D `(513, 1501)` STFT magnitude spectrogram (`numpy` and `math` ONLY).

1. Read ONLY these two files:
   - Your Round-0 baseline code: `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song3_blues_jazz__none_r0.py`
   - Your Round-0 **Cross-Family VLM Spectrogram Critic** JSON: `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song3_blues_jazz__none_r0__vlm.json`
   (Do NOT read any Non-LLM critic JSON or any other branch's files — strict ablation isolation!)
2. Carefully implement EVERY visual-acoustic improvement recommended by the VLM Spectrogram Critic (especially fixing the inverted consonant-to-vowel balance where consonant spikes hit ±0.6 while vowels sit near ±0.1, softening `/f/` vs `/s/` so `/f/` is diffuse & `/s/` stays strictly >4 kHz, restoring `/l/`, `/n/`, `/ŋ/`, and `/z/` voice bars + F3 on back vowels, turning the static 0–350 Hz smear into a crisp walking bass + 96 BPM 0.625 s swing groove with clear kick/snare, and eliminating the broadband noise wash in the mix and outro while making `"Blue rain falls so slow, sing a sweet song"` soulful and crystal clear!).
3. Write the improved script to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song3_blues_jazz__vlm_r1.py`
4. Hard constraints (strict AST audit):
   - ONLY `import numpy as np` and `import math` (ZERO `scipy`, ZERO `fft`/`ifft`/`stft`/`istft`, ZERO `1j` complex numbers, ZERO 1D time-domain waveform arrays).
   - Function `paint_spectrogram(freqs_hz, times_s)` returns finite `float64` `(513, 1501)` in `[-80.0, 0.0]` dB (peak-normalized to `0.0` dB).
   - You may verify shape/finite/AST via quick Python check only — do NOT run audio inversion yourself.
5. Reply concisely summarizing the exact changes you made in response to the VLM Critic.
```

---

## Section: `exp6_en_r2_metric`

### Song 1 (Starlight) — R2 Non-LLM Metric Critic
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:45:20Z`

```markdown
**Round 2 (Final Refinement) — `Non-LLM Audio/DSP Critic` Branch**:
1. Read ONLY your Round-1 Non-LLM Critic JSON:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song1_synth_ballad__nonllm_r1__nonllm.json`
   (Do NOT read any VLM critic files — strict ablation isolation!)
2. Awesome Round-1 jump: You fixed D minor (`D minor #1, r=0.720, margin=+0.113`) while keeping `100% Word Recall / 0% WER` and `0.0c Pitch MAE`!
3. For **Round 2 (Demo-Grade Final Polish)**, fix the remaining Non-LLM Critic items:
   - Lock **100 BPM tempo** (`est_bpm` is still `64.7` instead of `100.0` — check why onset autocorr picked the 0.927 s lag instead of `0.600 s` lag! Remember our Non-LLM BPM detector checks `flux = np.maximum(0, np.diff(np.log1p(P), axis=1)).sum(axis=0)` over `65–160 BPM` — make sure strong broadband/bass/kick/snare onsets land crisply every `0.600 s` (`100 BPM`) with minimal competing sub-beat flux so `0.600 s` is the dominant positive autocorrelation peak!).
   - Strengthen `melody_r` (currently `0.764` -> push toward `0.90+`) and `D minor` key margin even further (`r > 0.78`) while keeping `"Starlight shines so bright, stay with me tonight"` at `100%` Whisper clarity and making the whole 12-second synthwave ballad sound lush, rich, and demo-ready!
4. Write your final Round-2 code to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song1_synth_ballad__nonllm_r2.py`
   (Strict AST audit: `numpy` & `math` ONLY, `(513, 1501)` finite `float64` in `[-80.0, 0.0]` dB.) Reply concisely when done.
```

### Song 2 (Folk Waltz) — R2 Non-LLM Metric Critic
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:45:20Z`

```markdown
**Round 2 (Final Refinement) — `Non-LLM Audio/DSP Critic` Branch**:
1. Read ONLY your Round-1 Non-LLM Critic JSON:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song2_folk_waltz__nonllm_r1__nonllm.json`
   (Do NOT read any VLM critic files — strict ablation isolation!)
2. Phenomenal Round-1 jump: Composite leaped `88.1 -> 95.7`, `PitchMAE` dropped `200.0c -> 0.0c`, `BPM` nailed `89.3/90`, `G major` stayed #1 (`r=0.763, margin=+0.232`), and Whisper stayed `100% / 0% WER`!
3. For **Round 2 (Demo-Grade Final Polish)**, push this track toward near-perfection (`>98` composite & studio-demo musicality):
   - Raise `vocal_melody_corr_r` (currently `0.703` -> push to `0.95+`! Check which single note in Phrase 1 `[D4, E4, G4, B4, A4, G4]` or Phrase 2 `[A4, B4, G4]` caused pYIN to pick an octave/neighbor so all 9 notes track linearly with `r -> 1.0`!).
   - Keep `90 BPM` 3/4 waltz pulse locked, `G major` rich and warm (even stronger resonant acoustic guitar timbre & intro/outro artistry), and `"Silver moon shines so free, lead me home"` at 100% Whisper clarity!
4. Write your final Round-2 code to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song2_folk_waltz__nonllm_r2.py`
   (Strict AST audit: `numpy` & `math` ONLY, `(513, 1501)` finite `float64` in `[-80.0, 0.0]` dB.) Reply concisely when done.
```

### Song 3 (Blue Rain) — R2 Non-LLM Metric Critic
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:45:20Z`

```markdown
**Round 2 (Final Refinement) — `Non-LLM Audio/DSP Critic` Branch**:
1. Read ONLY your Round-1 Non-LLM Critic JSON:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song3_blues_jazz__nonllm_r1__nonllm.json`
   (Do NOT read any VLM critic files — strict ablation isolation!)
2. MASSIVE Round-1 rescue: Composite skyrocketed `66.8 -> 94.9 (+28.1!)`, `Word Recall` leaped `44% -> 89%`, `BPM` locked `96.2/96`, `PitchMAE = 0.0c`, and `melody_r = 1.000` (PERFECT 1.000!!)!
   Whisper now hears: `'The rain falls so slow. Sing a sweet song.'` — literally **8 of 9 words exact**, ONLY missing the very first word **`"Blue"`** (misheard as `"The"`)!
3. For **Round 2 (Demo-Grade Final Polish)**, nail **`"Blue"`** to achieve **100% Word Recall / 0% WER** while preserving EVERYTHING that is already perfect (`melody_r=1.000, PitchMAE=0.0c, BPM=96.2, A minor #1`):
   - Inspect `"Blue"` (`1.40–2.00 s`): Why did Whisper hear `"The"` instead of `"Blue"`? Make the bilabial voiced stop `/b/` unmistakable (clean `50 ms` quiet closure + low-frequency voice bar `110–250 Hz` + crisp bilabial low-mid burst `300–1400 Hz` — NOT dental/alveolar high energy!), followed by a clear rapid `/l/` lateral glide (`F2 ~1050->950`, `F3 ~2700`, `1800 Hz` zero) into a long, unmistakable high-back rounded **`/uː/`** (`F1 ~320 Hz`, `F2 ~850–950 Hz`, `F3 ~2300 Hz`, lasting ~280–320 ms — NOT a short schwa `"The"`!) with a tiny pause before `"rain"`'s `/r/`!
   - Also keep the blues-jazz Rhodes + walking bass groove warm and rich in Intro (`0–1.4 s`), Mid-Fill (`5.6–6.2 s`), and Outro (`10.4–12.0 s`), boosting `A minor` key `r` back above `0.78`!
4. Write your final Round-2 code to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song3_blues_jazz__nonllm_r2.py`
   (Strict AST audit: `numpy` & `math` ONLY, `(513, 1501)` finite `float64` in `[-80.0, 0.0]` dB.) Reply concisely when done.
```

---

## Section: `exp6_en_r2_vlm`

### Song 1 (Starlight) — R2 VLM Visual Critic
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:45:20Z`

```markdown
**Round 2 (Final Refinement) — `Cross-Family VLM Spectrogram Critic` Branch**:
1. Read ONLY your Round-1 Cross-Family VLM Critic JSON:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song1_synth_ballad__vlm_r1__vlm.json`
   (Do NOT read any Non-LLM critic JSON — strict ablation isolation!)
2. Carefully implement EVERY concrete visual-acoustic refinement recommended by the VLM Spectrogram Critic in Round 1 to elevate both lyric legibility and musical mix polish to studio demo quality while keeping all your Round-1 strengths intact!
3. Write your final Round-2 code to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song1_synth_ballad__vlm_r2.py`
   (Strict AST audit: `numpy` & `math` ONLY, `(513, 1501)` finite `float64` in `[-80.0, 0.0]` dB.) Reply concisely summarizing your Round-2 VLM-guided edits.
```

### Song 2 (Folk Waltz) — R2 VLM Visual Critic
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:45:20Z`

```markdown
**Round 2 (Final Refinement) — `Cross-Family VLM Spectrogram Critic` Branch**:
1. Read ONLY your Round-1 Cross-Family VLM Critic JSON:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song2_folk_waltz__vlm_r1__vlm.json`
   (Do NOT read any Non-LLM critic JSON — strict ablation isolation!)
2. Carefully implement EVERY concrete visual-acoustic refinement recommended by the VLM Spectrogram Critic in Round 1 to elevate both lyric legibility and 3/4 acoustic folk waltz artistry to studio demo quality while keeping all your Round-1 strengths intact!
3. Write your final Round-2 code to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song2_folk_waltz__vlm_r2.py`
   (Strict AST audit: `numpy` & `math` ONLY, `(513, 1501)` finite `float64` in `[-80.0, 0.0]` dB.) Reply concisely summarizing your Round-2 VLM-guided edits.
```

### Song 3 (Blue Rain) — R2 VLM Visual Critic
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T17:45:20Z`

```markdown
**Round 2 (Final Refinement) — `Cross-Family VLM Spectrogram Critic` Branch**:
1. Read ONLY your Round-1 Cross-Family VLM Critic JSON:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/diagnostics/song3_blues_jazz__vlm_r1__vlm.json`
   (Do NOT read any Non-LLM critic JSON — strict ablation isolation!)
2. Carefully implement EVERY concrete visual-acoustic refinement recommended by the VLM Spectrogram Critic in Round 1 to make every sung word of `"Blue rain falls so slow, sing a sweet song"` (especially `"Blue"` and any phonemes the VLM Critic flagged!) and the 96 BPM blues-jazz groove look and sound like a true studio demo!
3. Write your final Round-2 code to:
   `<REPO_ROOT>/results/exp6_critic_actor_songs/code/song3_blues_jazz__vlm_r2.py`
   (Strict AST audit: `numpy` & `math` ONLY, `(513, 1501)` finite `float64` in `[-80.0, 0.0]` dB.) Reply concisely summarizing your Round-2 VLM-guided edits.
```

---

## Section: `exp6_zh_songs_r0`

### Chinese Song Actor R0 (ZH-1 Guofeng)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T18:30:30Z`

```markdown
You are the Composer-Actor for Exp 6-ZH Song 1: **《月照山川》 (Moon Over Rivers and Mountains)** — a 12.0-second original **Chinese Guofeng Pentatonic Ballad (国风古韵五声抒情)** painted DIRECTLY onto a 2D STFT magnitude spectrogram canvas.

Write a clean, self-contained Python script at:
`<REPO_ROOT>/results/exp6_zh_vocal_songs/code/zh1_guofeng_moon__r0.py`

### Strict Pure-2D Canvas Rules (AST-audited!)
- Allowed imports ONLY: `import math` and `import numpy as np`.
- Define `def paint_spectrogram(freqs, times):` returning `S_db` (`np.ndarray`, shape `(513, 1501)`, float64, clipped to `[-80.0, 0.0]`, peak near `0.0 dB`).
- ZERO 1D waveform synthesis (`np.arange(16000*...)`), ZERO `fft/rfft/stft/istft/eval/exec/1j`. Everything must be computed purely as 2D `(freqs, times)` spectrogram magnitude envelopes (use `np.hypot` for incoherent energy summation and correlated Rayleigh magnitude speckle for fricatives/plucks/breath/drums).

### Song Specification (ZH-1)
- **Genre**: Chinese Guofeng Pentatonic Ballad (国风古韵五声抒情)
- **Key / Scale**: **D major** (D major pentatonic: `D, E, F#, A, B`; reinforce tonic D, dominant A, subdominant/sixth G, B, F# cleanly so Krumhansl-Schmuckler detects D major with high `r` and strong margin!)
- **Meter / Tempo**: **4/4, 84 BPM** (exact beat period = `60.0 / 84.0 = 0.714286 s`; align Guzheng arpeggio/pluck onsets, Dagu downbeats, and bass root attacks tightly to the 84 BPM grid!)
- **Lyrics (Mandarin Chinese, 10 characters total)**: `"明月照山川，清风入梦来"`
  - **Phrase 1 (`1.40 – 5.60 s`, 5 syllables, `0.84 s` each)**:
    1. `明` (`míng`, Tone 2, `1.40–2.24 s`, MIDI **64 = E4 = 329.63 Hz**): warm `/m/` nasal murmur (`250 Hz` + antiformant) -> bright `/i/` (`F1=300, F2=2250, F3=2950`) -> velar nasal `/ŋ/` coda (`F1=280, F2=1800` attenuated). Gentle Tone-2 rising approach (`-0.45` semitone onset smoothly reaching exact `64.0` for the core 60% of the syllable).
    2. `月` (`yuè`, Tone 4, `2.24–3.08 s`, MIDI **66 = F#4 = 369.99 Hz**): rounded palatal glide `/y/` (`F1=290, F2=2050, F3=2420`) -> open mid `/ɛ/` (`F1=560, F2=1820, F3=2550`), with crisp subtle Tone-4 falling tail (`-0.5` semitone in final 20%) while vowel nucleus sits strictly on `66.0`.
    3. `照` (`zhào`, Tone 4, `3.08–3.92 s`, MIDI **69 = A4 = 440.00 Hz**): brief 30 ms closure + crisp retroflex affricate `/zh/` burst/frication (`2.3–4.1 kHz`, peak `3.1 kHz`, 45 ms) -> wide diphthong `/a/` (`F1=780, F2=1220, F3=2550`) gliding smoothly to `/u/` (`F1=360, F2=780, F3=2400`) + subtle Tone-4 tail.
    4. `山` (`shān`, Tone 1, `3.92–4.76 s`, MIDI **71 = B4 = 493.88 Hz**): crisp retroflex fricative `/sh/` (`2.2–4.2 kHz`, peak `3.0 kHz`, 95 ms, strong Rayleigh speckle) -> steady open `/a/` (`F1=780, F2=1280, F3=2580`) -> alveolar nasal `/n/` (`F1=290, F2=1600`, soft). Steady flat Tone 1 locked on `71.0` with warm 5.2 Hz vibrato.
    5. `川` (`chuān`, Tone 1, `4.76–5.60 s`, MIDI **66 = F#4 = 369.99 Hz**): brief closure + strongly aspirated retroflex affricate `/ch/` burst & aspiration (`2.2–4.4 kHz`, 95 ms) -> triphthong `/u/` (`F1=340, F2=780`) -> `/a/` (`F1=760, F2=1280`) -> `/n/` nasal coda, steady Tone 1 on `66.0`.
  - **Phrase 2 (`6.20 – 10.40 s`, 5 syllables, `0.84 s` each)**:
    1. `清` (`qīng`, Tone 1, `6.20–7.04 s`, MIDI **69 = A4 = 440.00 Hz**): brief closure + crisp aspirated alveolo-palatal affricate `/q/` (`3.4–6.2 kHz`, peak `4.5 kHz`, 95 ms) -> crisp `/i/` (`F1=290, F2=2280, F3=3000`) -> `/ŋ/` coda, steady Tone 1 on `69.0`.
    2. `风` (`fēng`, Tone 1, `7.04–7.88 s`, MIDI **71 = B4 = 493.88 Hz**): clear labiodental fricative `/f/` (broadband `1.6–7.2 kHz` diffuse frication with gentle mid-high peak, 95 ms) -> mid-back `/ɤ/` (`F1=480, F2=1150, F3=2550`) -> `/ŋ/` coda, steady Tone 1 on `71.0`.
    3. `入` (`rù`, Tone 4, `7.88–8.72 s`, MIDI **69 = A4 = 440.00 Hz**): distinct Mandarin voiced retroflex `/r/` onset (low F3 dip `F1=360, F2=1350, F3=1680` + soft `2.2–3.8 kHz` voiced frication) -> tight high rounded `/u/` (`F1=320, F2=720, F3=2350`) with subtle Tone-4 release, core locked on `69.0`.
    4. `梦` (`mèng`, Tone 4, `8.72–9.56 s`, MIDI **66 = F#4 = 369.99 Hz**): warm `/m/` nasal murmur (`250 Hz` strong low murmur, 75 ms) -> `/ɤ/` (`F1=470, F2=1140, F3=2550`) -> `/ŋ/` velar nasal coda, core locked on `66.0` with subtle Tone-4 fall at tail.
    5. `来` (`lái`, Tone 2, `9.56–10.40 s`, MIDI **62 = D4 = 293.66 Hz**): clean voiced lateral `/l/` onset (`F1=340, F2=1150, F3=2680`, 70 ms) -> wide luminous diphthong `/a/` (`F1=780, F2=1320`) gliding clearly up to `/i/` (`F1=330, F2=2180, F3=2900`), Tone-2 gentle rising approach reaching `62.0` tonic with warm lyrical vibrato cadence.

### Accompaniment Craftsmanship (Guofeng Demo Polish)
- **Guzheng (古筝)**: Sweeping pentatonic glissando in intro (`0.0–1.35 s`, notes `D3-E3-F#3-A3-B3-D4-E4-F#4-A4`) and gentle cascading pentatonic outro (`10.45–11.9 s`), plus rhythmic plucked pentatonic arpeggios locked to exact 84 BPM eighth/quarter grid (`0.7143 s` beat). Give each pluck a crisp 18 ms high-frequency pluck transient + resonant string harmonics decaying exponentially (`tau ~ 0.45–0.90 s`).
- **Xiao / Dizi (箫/竹笛)**: Expressive airy pentatonic counter-melody flourish in intro (`0.6–1.35 s`) and outro (`10.6–11.8 s`) with pure fundamental + gentle 2nd/3rd harmonics + narrowband breath whisper around `2.4–4.2 kHz`.
- **Dagu (大鼓) & Bass**: Deep resonant Dagu drum hit on beats 1 and 3 (`55–120 Hz` low punchy resonance + brief skin transient) locked to exact 84 BPM, plus warm sustained bass roots (`D2–A1–B1–G2`, `55–147 Hz`) reinforcing D major strongly.
- **Vocal-Pocket Ducking**: During `1.40–5.60 s` and `6.20–10.40 s`, duck accompaniment harmonics in `600–3500 Hz` by ~13 dB so the Mandarin vocal formants (`F1/F2/F3`, narrow Lorentzian bandwidths `60–115 Hz`) and consonants shine with `+8 to +12 dB` contrast above the instrumental pocket! Also reinforce vocal `F0`, `2*F0`, `3*F0` cleanly so pYIN tracks every note accurately.

### Verification Before Returning
After writing the file, run a quick python check via `run_command` to confirm:
1. `ast_audit` passes (`from exp6_zh_critic_actor_engine import ast_audit, FREQS, TIMES`).
2. `paint_spectrogram(FREQS, TIMES)` runs cleanly, returns shape `(513, 1501)`, all finite, peak near `0 dB`, dynamic range > 40 dB.
Return a short summary of the file path and verification check.
```

### Chinese Song Actor R0 (ZH-2 Mandopop)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T18:30:30Z`

```markdown
You are the Composer-Actor for Exp 6-ZH Song 2: **《星光照亮黑夜》 (Starlight Lights the Night)** — a 12.0-second original **Mandopop Piano Ballad (华语流行钢琴抒情)** painted DIRECTLY onto a 2D STFT magnitude spectrogram canvas.

Write a clean, self-contained Python script at:
`<REPO_ROOT>/results/exp6_zh_vocal_songs/code/zh2_mandopop_piano__r0.py`

### Strict Pure-2D Canvas Rules (AST-audited!)
- Allowed imports ONLY: `import math` and `import numpy as np`.
- Define `def paint_spectrogram(freqs, times):` returning `S_db` (`np.ndarray`, shape `(513, 1501)`, float64, clipped to `[-80.0, 0.0]`, peak near `0.0 dB`).
- ZERO 1D waveform synthesis (`np.arange(16000*...)`), ZERO `fft/rfft/stft/istft/eval/exec/1j`. Everything must be computed purely as 2D `(freqs, times)` spectrogram magnitude envelopes (use `np.hypot` for incoherent energy summation and correlated Rayleigh magnitude speckle for fricatives/hammer attacks/drums).

### Song Specification (ZH-2)
- **Genre**: Mandopop Piano Ballad (华语流行钢琴抒情)
- **Key / Progression**: **C major** (`C – G – Am – F – C – G – C`, reinforce C major triad `C-E-G` and dominant `G-B-D` cleanly so Krumhansl-Schmuckler detects C major with high `r` and strong margin!)
- **Meter / Tempo**: **4/4, 88 BPM** (exact beat period = `60.0 / 88.0 = 0.681818 s`; align piano chord/arpeggio attacks, bass roots, and soft ballad heartbeat kick/rimshot tightly to the 88 BPM grid!)
- **Lyrics (Mandarin Chinese, 12 characters total)**: `"星光照亮黑夜，我在等你回来"`
  - **Phrase 1 (`1.40 – 5.60 s`, 6 syllables, `0.70 s` each)**:
    1. `星` (`xīng`, Tone 1, `1.40–2.10 s`, MIDI **64 = E4 = 329.63 Hz**): bright alveolo-palatal fricative `/x/` (`3.2–6.0 kHz`, peak `4.4 kHz`, 90 ms) -> crisp high front `/i/` (`F1=290, F2=2280, F3=3000`) -> `/ŋ/` coda, steady Tone 1 locked on `64.0`.
    2. `光` (`guāng`, Tone 1, `2.10–2.80 s`, MIDI **67 = G4 = 392.00 Hz**): brief 30 ms closure + clean unaspirated velar stop burst `/g/` (`1.7–2.6 kHz`, 22 ms) -> smooth glide `/u/` (`F1=340, F2=760`) -> open `/a/` (`F1=780, F2=1220`) -> velar nasal `/ŋ/`, steady Tone 1 on `67.0`.
    3. `照` (`zhào`, Tone 4, `2.80–3.50 s`, MIDI **69 = A4 = 440.00 Hz**): brief closure + crisp retroflex affricate `/zh/` (`2.3–4.1 kHz`, 50 ms) -> diphthong `/a/` (`780/1220`) -> `/u/` (`360/780`), core locked on `69.0` + subtle Tone-4 fall at tail.
    4. `亮` (`liàng`, Tone 4, `3.50–4.20 s`, MIDI **67 = G4 = 392.00 Hz**): clear lateral `/l/` (`F1=330, F2=1160, F3=2680`, 60 ms) -> glide `/i/` (`300/2200`) -> open `/a/` (`770/1260`) -> `/ŋ/` coda, core locked on `67.0` + subtle Tone-4 tail.
    5. `黑` (`hēi`, Tone 1, `4.20–4.90 s`, MIDI **64 = E4 = 329.63 Hz**): distinct breathy velar fricative `/h/` (`1.3–3.6 kHz`, peak `2.2 kHz`, 85 ms) -> bright diphthong `/e/` (`F1=470, F2=1850`) gliding smoothly to `/i/` (`F1=300, F2=2260, F3=2950`), steady Tone 1 on `64.0`.
    6. `夜` (`yè`, Tone 4, `4.90–5.60 s`, MIDI **62 = D4 = 293.66 Hz**): clear palatal glide `/i/` (`F1=295, F2=2240, F3=2950`) -> open mid `/ɛ/` (`F1=560, F2=1860, F3=2580`), core locked on `62.0` + subtle Tone-4 tail.
  - **Phrase 2 (`6.20 – 10.40 s`, 6 syllables, `0.70 s` each)**:
    1. `我` (`wǒ`, Tone 3, `6.20–6.90 s`, MIDI **60 = C4 = 261.63 Hz**): smooth rounded labiovelar glide `/u/` (`F1=330, F2=700, F3=2350`) -> warm rounded `/o/` (`F1=520, F2=900, F3=2450`), gentle Tone-3 low scoop (`-0.4` st dip in first 25% returning firmly to `60.0`).
    2. `在` (`zài`, Tone 4, `6.90–7.60 s`, MIDI **62 = D4 = 293.66 Hz**): crisp unaspirated alveolar affricate `/z/` (brief closure + bright `4.6–7.5 kHz` burst/sibilance, 55 ms) -> wide diphthong `/a/` (`780/1300`) -> `/i/` (`320/2200`), core locked on `62.0` + subtle Tone-4 fall.
    3. `等` (`děng`, Tone 3, `7.60–8.30 s`, MIDI **64 = E4 = 329.63 Hz**): brief 30 ms closure + crisp unaspirated alveolar stop burst `/d/` (`2.8–4.6 kHz`, 22 ms) -> mid `/ɤ/` (`F1=480, F2=1180, F3=2550`) -> `/ŋ/` coda, subtle Tone-3 dip then steady `64.0`.
    4. `你` (`nǐ`, Tone 3, `8.30–9.00 s`, MIDI **67 = G4 = 392.00 Hz**): clear alveolar nasal `/n/` murmur (`250 Hz` + antiformant `~1500 Hz`, 65 ms) -> crisp high front `/i/` (`F1=290, F2=2280, F3=3020`), subtle Tone-3 dip then bright `67.0`.
    5. `回` (`huí`, Tone 2, `9.00–9.70 s`, MIDI **64 = E4 = 329.63 Hz**): breathy velar fricative `/h/` (`1.3–3.6 kHz`, 75 ms) -> rounded glide `/u/` (`340/750`) -> `/e/` (`460/1750`) -> `/i/` (`300/2240`), gentle Tone-2 rising approach to `64.0`.
    6. `来` (`lái`, Tone 2, `9.70–10.40 s`, MIDI **60 = C4 = 261.63 Hz**): warm voiced lateral `/l/` (`340/1150/2680`, 60 ms) -> wide diphthong `/a/` (`780/1320`) -> `/i/` (`320/2200`), Tone-2 gentle rise reaching warm sustained `60.0` C4 tonic with expressive 5.2 Hz vibrato!

### Accompaniment Craftsmanship (Mandopop Piano Ballad Polish)
- **Acoustic Piano**: Expressive broken-chord arpeggios & resonant chords in `C – G – Am – F` during intro (`0.0–1.4 s`) and warm resolving `F – G – C` cadence in outro (`10.4–12.0 s`), with subtle soft felt-hammer transients (15 ms) and realistic frequency-dependent piano harmonic decay (upper partials decay faster than low partials).
- **Warm String Pad & Sub-Bass**: Lush slow-swell string ensemble in the background + deep resonant bass roots (`C2–G1–A1–F1`, `44–131 Hz`) + gentle heartbeat ballad kick (beat 1 & 3) and soft rimshot (beat 2 & 4) locked tightly to exact **88 BPM** (`0.6818 s` beat period).
- **Vocal-Pocket Ducking**: During `1.40–5.60 s` and `6.20–10.40 s`, duck piano upper harmonics and strings in `600–3500 Hz` by ~13 dB so the Mandopop vocal formants (`F1/F2/F3`, narrow Lorentzian bandwidths `60–115 Hz`) and crisp Mandarin consonants stand out cleanly (`+8 to +12 dB` vocal pocket contrast) while keeping vocal `F0`, `2*F0`, `3*F0` strong for exact pYIN melody tracking!

### Verification Before Returning
After writing the file, run a quick python check via `run_command` to confirm:
1. `ast_audit` passes (`from exp6_zh_critic_actor_engine import ast_audit, FREQS, TIMES`).
2. `paint_spectrogram(FREQS, TIMES)` runs cleanly, returns shape `(513, 1501)`, all finite, peak near `0 dB`, dynamic range > 40 dB.
Return a short summary of the file path and verification check.
```

### Chinese Song Actor R0 (ZH-3 City-Pop)
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T18:30:30Z`

```markdown
You are the Composer-Actor for Exp 6-ZH Song 3: **《小雨慢慢落下》 (Gentle Rain Falls Slowly)** — a 12.0-second original **Mandarin City-Pop / Neo-Soul R&B Groove (都市霓虹 R&B)** painted DIRECTLY onto a 2D STFT magnitude spectrogram canvas.

Write a clean, self-contained Python script at:
`<REPO_ROOT>/results/exp6_zh_vocal_songs/code/zh3_citypop_rain__r0.py`

### Strict Pure-2D Canvas Rules (AST-audited!)
- Allowed imports ONLY: `import math` and `import numpy as np`.
- Define `def paint_spectrogram(freqs, times):` returning `S_db` (`np.ndarray`, shape `(513, 1501)`, float64, clipped to `[-80.0, 0.0]`, peak near `0.0 dB`).
- ZERO 1D waveform synthesis (`np.arange(16000*...)`), ZERO `fft/rfft/stft/istft/eval/exec/1j`. Everything must be computed purely as 2D `(freqs, times)` spectrogram magnitude envelopes (use `np.hypot` for incoherent energy summation and correlated Rayleigh magnitude speckle for fricatives/hi-hats/snare).

### Song Specification (ZH-3)
- **Genre**: Mandarin City-Pop / Neo-Soul R&B Groove (都市霓虹 R&B)
- **Key / Progression**: **A minor** (`Am9 – Dm9 – G13 – E7 – Am9`; strongly reinforce A minor tonic `A-C-E`, subdominant `D-F-A`, and dominant `E` so Krumhansl-Schmuckler detects A minor cleanly with high `r` and strong margin!)
- **Meter / Tempo**: **4/4, 96 BPM** (exact beat period = `60.0 / 96.0 = 0.625000 s`; lock kick beats 1/3, snappy snare beats 2/4, glossy 8th-note hi-hats, and groovy bass roots tightly to exact 96 BPM!)
- **Lyrics (Mandarin Chinese, 12 characters total)**: `"小雨慢慢落下，城市灯火闪烁"`
  - **Phrase 1 (`1.40 – 5.60 s`, 6 syllables, `0.70 s` each)**:
    1. `小` (`xiǎo`, Tone 3, `1.40–2.10 s`, MIDI **60 = C4 = 261.63 Hz**): crisp alveolo-palatal fricative `/x/` (`3.2–6.0 kHz`, peak `4.4 kHz`, 85 ms) -> clear triphthong `/i/` (`300/2220`) -> `/a/` (`770/1260`) -> `/u/` (`360/780`), subtle Tone-3 dip then core locked on `60.0`.
    2. `雨` (`yǔ`, Tone 3, `2.10–2.80 s`, MIDI **62 = D4 = 293.66 Hz**): distinct high front rounded vowel `/y/` (`F1=285, F2=2020, F3=2380` — tightly rounded F2/F3 close together!), subtle Tone-3 dip then warm core locked on `62.0`.
    3. `慢` (`màn`, Tone 4, `2.80–3.50 s`, MIDI **64 = E4 = 329.63 Hz**): strong bilabial nasal `/m/` murmur (`250 Hz`, 65 ms) -> wide open `/a/` (`F1=780, F2=1260, F3=2580`) -> alveolar nasal `/n/` coda, core locked on `64.0` + subtle Tone-4 fall at tail.
    4. `慢` (`màn`, Tone 4, `3.50–4.20 s`, MIDI **62 = D4 = 293.66 Hz**): crisp syllable separation (`30 ms` dip) -> second `/m/` murmur (`250 Hz`, 65 ms) -> `/a/` (`780/1260`) -> `/n/` coda, core locked on `62.0` + subtle Tone-4 fall.
    5. `落` (`luò`, Tone 4, `4.20–4.90 s`, MIDI **60 = C4 = 261.63 Hz**): clear lateral `/l/` (`F1=330, F2=1150, F3=2680`, 60 ms) -> rounded glide `/u/` (`340/740`) -> warm `/o/` (`520/920, F3=2450`), core locked on `60.0` + Tone-4 release.
    6. `下` (`xià`, Tone 4, `4.90–5.60 s`, MIDI **57 = A3 = 220.00 Hz**): crisp palatal fricative `/x/` (`3.2–6.0 kHz`, peak `4.4 kHz`, 85 ms) -> glide `/i/` (`300/2220`) -> wide open `/a/` (`780/1280`), core locked on `57.0` + Tone-4 release.
  - **Phrase 2 (`6.20 – 10.40 s`, 6 syllables, `0.70 s` each)**:
    1. `城` (`chéng`, Tone 2, `6.20–6.90 s`, MIDI **60 = C4 = 261.63 Hz**): brief closure + strongly aspirated retroflex affricate `/ch/` (`2.2–4.3 kHz`, peak `3.0 kHz`, 90 ms) -> mid `/ɤ/` (`F1=480, F2=1180, F3=2550`) -> `/ŋ/` coda, gentle Tone-2 rising approach to `60.0`.
    2. `市` (`shì`, Tone 4, `6.90–7.60 s`, MIDI **62 = D4 = 293.66 Hz**): crisp retroflex fricative `/sh/` (`2.2–4.2 kHz`, peak `3.0 kHz`, 90 ms) -> authentic Mandarin retroflex apical vowel `[ʅ]` (`F1=380, F2=1420, F3=2150`, crisp and sustained!), core locked on `62.0` + Tone-4 release.
    3. `灯` (`dēng`, Tone 1, `7.60–8.30 s`, MIDI **64 = E4 = 329.63 Hz**): brief closure + crisp unaspirated alveolar stop burst `/d/` (`2.8–4.6 kHz`, 22 ms) -> mid `/ɤ/` (`480/1180/2550`) -> `/ŋ/` coda, steady flat Tone 1 on `64.0`.
    4. `火` (`huǒ`, Tone 3, `8.30–9.00 s`, MIDI **67 = G4 = 392.00 Hz**): distinct breathy velar fricative `/h/` (`1.3–3.6 kHz`, 75 ms) -> rounded glide `/u/` (`340/740`) -> warm `/o/` (`530/920`), subtle Tone-3 dip then core locked on `67.0`.
    5. `闪` (`shǎn`, Tone 3, `9.00–9.70 s`, MIDI **64 = E4 = 329.63 Hz**): crisp retroflex fricative `/sh/` (`2.2–4.2 kHz`, peak `3.0 kHz`, 90 ms) -> open `/a/` (`780/1280`) -> `/n/` coda, subtle Tone-3 dip then core locked on `64.0`.
    6. `烁` (`shuò`, Tone 4, `9.70–10.40 s`, MIDI **57 = A3 = 220.00 Hz**): crisp retroflex fricative `/sh/` (`2.2–4.2 kHz`, 85 ms) -> rounded glide `/u/` (`340/750`) -> warm `/o/` (`520/920`), core locked on `57.0` A3 tonic with expressive soulful vibrato!

### Accompaniment Craftsmanship (City-Pop / Neo-Soul Polish)
- **Rhodes Electric Piano**: Lush `Am9 – Dm9 – G13 – E7 – Am9` chord stabs & warm electric-bell tine attacks (brief bright harmonic ping at `4x–6x` fundamental + pure warm sine-like fundamental/2nd/3rd harmonics).
- **City-Pop Synth Bass & Groove**: Bouncy punchy bassline (`A1–D2–G1–E1`, `55–147 Hz`) + tight 96 BPM kick (beats 1 & 3), snappy crisp snare (beats 2 & 4, `180–260 Hz` body + `1.8–6.5 kHz` snare wire snap), and silky brushed 8th-note hi-hat groove (`5.2–7.6 kHz`, kept gently below vocal sibilants during singing!).
- **Neon Synth Chime Accent**: Dreamy retro bell-chime arpeggio motif in intro (`0.0–1.35 s`) and resolving fade in outro (`10.45–11.9 s`).
- **Vocal-Pocket Ducking**: During `1.40–5.60 s` and `6.20–10.40 s`, duck Rhodes & mid-band harmonics in `600–3500 Hz` by ~13 dB so the Mandarin vocal formants (`F1/F2/F3`, narrow Lorentzian bandwidths `60–115 Hz`) and crisp palatal/retroflex consonants shine with `+8 to +12 dB` contrast above the instrumental pocket! Keep vocal `F0`, `2*F0`, `3*F0` strong for exact pYIN tracking (note A3 = 220 Hz is cleanly above pYIN fmin=185 Hz!).

### Verification Before Returning
After writing the file, run a quick python check via `run_command` to confirm:
1. `ast_audit` passes (`from exp6_zh_critic_actor_engine import ast_audit, FREQS, TIMES`).
2. `paint_spectrogram(FREQS, TIMES)` runs cleanly, returns shape `(513, 1501)`, all finite, peak near `0 dB`, dynamic range > 40 dB.
Return a short summary of the file path and verification check.
```

---

## Section: `exp6_zh_songs_r1`

### ZH-1 《月照山川》 — R1 Revision
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T18:58:09Z`

```markdown
FANTASTIC Round-0 breakthrough on ZH-1 **《月照山川》**!! Whisper-large-v3 ALREADY transcribed your pure-2D spectrogram as:
**`'明月照山川,青春如梦来。'`** — **100% verbatim on Phrase 1 (`明月照山川` 5/5!)**, plus exact `D major` (`r=0.845, margin=0.088`), `83.3/84 BPM`, and `+9.4 dB` vocal pocket!

Now write Round 1 (`zh1_guofeng_moon__r1.py`) at:
`<REPO_ROOT>/results/exp6_zh_vocal_songs/code/zh1_guofeng_moon__r1.py`

Apply these 3 surgical Critic fixes to push ZH-1 to **100% verbatim Hanzi (`明月照山川，清风入梦来`) AND `0.0 cents` pYIN pitch lock**:
1. **Fix Octave-Below pYIN Jump (`1200 c -> 0 c`)**:
   - In R0, pYIN dropped exactly 1 octave below (`-12.0` semitones) on `月(54 vs 66), 山(59 vs 71), 川(54 vs 66), 清(57 vs 69), 风(59 vs 71), 入(57 vs 69), 梦(54 vs 66)` because accompaniment bass/Guzheng harmonics in `185–270 Hz` outcompeted the vocal fundamental `F0` (`330–494 Hz`).
   - Fix: (a) **Boost the vocal fundamental `H1 (F0)` by `+6 to +8 dB`** (strong clean fundamental peak + strong `H2`) across all 10 syllables, AND (b) **duck Guzheng/pad/bass harmonics in `170–310 Hz` by `-12 dB` during `1.40–5.60 s` and `6.20–10.40 s`** (keep deep bass roots `D2/A1/B1/G2` at `55–147 Hz` rich and warm!).
2. **Fix `风 fēng` (Whisper heard `春 chūn` instead of `风 fēng`!)**:
   - Diagnostic inspection showed your `/f/` at `t=7.04 s` was a massive dark vertical spike shooting all the way to `8000 Hz`, sounding like an aspirated retroflex affricate `/ch/`!
   - Fix: Reduce `/f/` amplitude by **`-10 to -12 dB`** so it is a gentle, soft, diffuse labiodental breath friction (`1.6–5.8 kHz`, zero harsh vertical burst, smooth cosine envelope), followed by a rich, warm `/ɤ/` (`F1=500, F2=1080, F3=2550`) -> clear velar nasal `/ŋ/` (`F1=280, F2=1000`, open mid-back, NOT rounded `/u/`!).
3. **Polish `清 qīng` & `入 rù` (keeping `明月照山川` and `梦来` intact!)**:
   - For `清` (`6.20–7.04 s`): keep crisp aspirated palatal `/q/` (`3.5–6.2 kHz`, slightly softer peak so it doesn't distort) -> crystal-clear high front `/i/` (`F1=285, F2=2320, F3=3050`) -> `/ŋ/` coda, steady flat Tone 1 at `69.0`.
   - For `入` (`7.88–8.72 s`): keep distinct Mandarin retroflex `/r/` (`F3` dip to `1680 Hz`, gentle voiced friction — avoid harsh burst) -> tight high back `/u/` (`F1=310, F2=700, F3=2350`) with a **crisp Tone-4 falling release** (vowel nucleus starts right on `69.0` for clean pYIN median, then glides down `-1.2` semitones in final 35%!).
   - Keep `明月照山川` and `梦来` virtually unchanged phonetically (just applying the `H1` boost for `0.0 c` pYIN lock!).

Verify `ast_audit`, shape `(513, 1501)`, finite, and local pYIN pitch check (confirm all 10 syllables track exact target MIDI `[64,66,69,71,66 | 69,71,69,66,62]` with ZERO octave drops!) before replying!
```

### ZH-2 《星光照亮黑夜》 — R1 Revision
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T18:58:09Z`

```markdown
Great musical foundation on Round 0 of ZH-2 **《星光照亮黑夜》**: Key (`C major, r=0.871, margin=0.099`), BPM (`87.2/88`), pYIN Pitch (`0.0 cents MAE, r=0.999`), and Vocal Pocket (`+11.5 dB`) are ALREADY near-perfect!

However, Whisper-large-v3 (`language="zh"`) failed to pick up the sung Mandarin lyrics in R0 (`0%` recall — treated the mix as non-speech music!). Visual spectrogram inspection revealed the EXACT two acoustic causes:
1. **Loud `4.5–8.0 kHz` vertical rimshot/percussion stripes cutting through EVERY sung syllable (`1.40–10.40 s`)**: In the wideband spectrogram, sharp high-frequency rimshot/hammer transients at `4.5–8 kHz` repeat every `0.68 s` directly on top of the vocal phrases, confusing Whisper's speech detector!
2. **Vocal vowel amplitude crushed by huge transient spikes**: The top waveform panel shows massive consonant/rimshot spikes hitting `±0.95`, which forced the 16-bit WAV peak normalization to crush the sung vowel body down to only `±0.20` (compare to ZH-1 Guofeng, where clean `±0.55–0.65` vowel envelopes & zero 4–8 kHz percussion spikes during singing already achieved **70% verbatim Mandarin Hanzi on R0**!).

Now write Round 1 (`zh2_mandopop_piano__r1.py`) at:
`<REPO_ROOT>/results/exp6_zh_vocal_songs/code/zh2_mandopop_piano__r1.py`

Apply these 3 surgical fixes while preserving your exact `C major` key, `88 BPM` grid, and `0.0 c` pitch tracking:
1. **Clear `3.0–8.0 kHz` of ALL percussion/piano transients during singing (`1.40–5.60 s` & `6.20–10.40 s`)**:
   - Keep the bright piano hammer attack and gentle rimshot full-strength in the **intro (`0.0–1.35 s`)**, **bridge (`5.65–6.15 s`)**, and **outro (`10.45–12.0 s`)**.
   - During singing (`1.40–5.60 s` and `6.20–10.40 s`), **duck ALL rimshot/piano energy above `2.5 kHz` by `-20 dB`** (zero high-frequency vertical stripes colliding with vocals!), keeping the warm low piano chords (`<550 Hz`), deep bass (`C2–G1–A1–F1`), and soft low heartbeat kick (`55–140 Hz`, beats 1/3) cleanly locked to `88 BPM`!
2. **Boost vocal vowel body & cap consonant spikes (`±0.55–0.65` lush vocal envelope!)**:
   - Cap all vocal fricative/burst amplitudes so they stay balanced (`~0.35–0.55` relative to vocal formant peaks, NEVER spiking `3x` louder than vowels!).
   - Lift vocal vowel `F1/F2/F3` body cleanly by `+6 dB` relative to accompaniment so the sung vowels dominate the waveform (`±0.55–0.65` amplitude envelope, crisp dark formant bands in wideband `0.3–3.5 kHz` just like ZH-1!).
3. **Sharpen Mandarin syllable boundaries & natural lexical-tone contours (`星光照亮黑夜，我在等你回来`)**:
   - Insert brief crisp `25–35 ms` energy dips between adjacent voiced syllables (`光→照`, `照→亮`, `黑→夜`, `我→在`, `等→你`, `你→回`, `回→来`) so Whisper cleanly segments all 12 Chinese characters!
   - Make `星(xīng)` `/x/` crisp (`3.2–5.8 kHz`, gentle not spiky) -> `/iŋ/`; `光(guāng)` clear `/g/` burst + `/u-a-ŋ/`; `照(zhào)` crisp `/zh/` (`2.3–4.0 kHz`) + `/au/` with Tone-4 fall; `亮(liàng)` `/l/` + `/i-a-ŋ/` Tone-4 fall; `黑(hēi)` soft `/h/` (`1.4–3.2 kHz`) + `/ei/`; `夜(yè)` `/i-ɛ/` Tone-4 fall; `我(wǒ)` `/u-o/` gentle Tone-3 scoop; `在(zài)` crisp `/z/` (`4.6–7.2 kHz`, controlled amp) + `/ai/` Tone-4 fall; `等(děng)` crisp `/d/` burst + `/ɤŋ/`; `你(nǐ)` clear `/n/` murmur + bright `/i/`; `回(huí)` soft `/h/` + `/u-e-i/` Tone-2 rise; `来(lái)` clear `/l/` + `/ai/` Tone-2 rise. Keep the core 55% of each vowel firmly on target MIDI `[64,67,69,67,64,62 | 60,62,64,67,64,60]`!

Verify `ast_audit`, shape `(513, 1501)`, finite, zero huge transient spikes crushing vowel RMS, and exact Key/BPM/Pitch before replying!
```

### ZH-3 《小雨慢慢落下》 — R1 Revision
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T18:58:09Z`

```markdown
Awesome musical foundation on Round 0 of ZH-3 **《小雨慢慢落下》**: Key (`A minor, r=0.815, margin=0.177`), BPM (`96.2/96`), pYIN Pitch (`0.0 cents MAE, r=1.000`), and Vocal Pocket (`+13.4 dB`) are ALREADY perfect!

However, Whisper-large-v3 (`language="zh"`) failed to transcribe the sung Mandarin lyrics in R0 (`0%` recall — treated the mix as non-speech music!). Visual spectrogram inspection revealed the EXACT two acoustic causes:
1. **Relentless 8th-note hi-hat & snare-wire vertical black bars (`4.5–8.0 kHz`) cutting right across EVERY sung syllable (`1.40–10.40 s`)**: In the wideband spectrogram, dark vertical hi-hat/snare noise stripes repeat every `0.31 s` right on top of the vocal phrases, masking every Mandarin fricative (`/x, ch, sh, h/`) and causing Whisper to flag the track as instrumental drums!
2. **Thin vocal envelope crushed by percussion/consonant spikes**: The sung vowel amplitude sits around `±0.25` while drum/consonant spikes hit `±0.85` (compare to ZH-1 Guofeng, which has ZERO 4–8 kHz percussion streaks during singing and a rich `±0.55–0.65` vocal envelope, and ALREADY achieved **70% verbatim Mandarin Hanzi on R0**!).

Now write Round 1 (`zh3_citypop_rain__r1.py`) at:
`<REPO_ROOT>/results/exp6_zh_vocal_songs/code/zh3_citypop_rain__r1.py`

Apply these 3 surgical fixes while preserving your exact `A minor` key, `96 BPM` groove, and `0.0 c` pitch tracking:
1. **Duck ALL hi-hat & snare high-frequency noise (`>2.2 kHz`) by `-20 dB` during singing (`1.40–5.60 s` & `6.20–10.40 s`)**:
   - Keep the glossy 8th-note hi-hats, crisp snare wire snap, and neon chimes full-strength in the **intro (`0.0–1.35 s`)**, **bridge (`5.65–6.15 s`)**, and **outro (`10.45–12.0 s`)**!
   - During singing (`1.40–5.60 s` and `6.20–10.40 s`), keep ONLY the warm kick (`55–135 Hz`, beats 1 & 3), soft low snare body (`170–270 Hz`, beats 2 & 4, ZERO `>2.2 kHz` wire hash!), groovy synth bass (`55–180 Hz`), and warm low Rhodes chords (`<550 Hz`) — leaving `2.2–8.0 kHz` completely clear for Mandarin speech consonants!
2. **Boost vocal vowel body & cap consonant spikes (`±0.55–0.65` confident vocal envelope!)**:
   - Ensure vocal fricatives (`/x, ch, sh, h/`) are well-proportioned (`~0.35–0.55` relative to vowel formant peaks, never spiking to `±0.9` and compressing the mix), and raise vocal vowel body (`F1/F2/F3` Lorentzian peaks) cleanly so the sung vocal envelope sits richly at `±0.55–0.65`!
3. **Sharpen Mandarin syllable clarity (`小雨慢慢落下，城市灯火闪烁`)**:
   - Insert crisp `25–35 ms` energy dips between adjacent syllables so Whisper cleanly separates all 12 characters (`小-雨-慢-慢-落-下`, `城-市-灯-火-闪-烁`)!
   - Make palatal `/x/` (`小 xiǎo`, `下 xià`, `3.3–6.0 kHz`) clearly distinct from retroflex `/ch, sh/` (`城 chéng`, `市 shì`, `闪 shǎn`, `烁 shuò`, `2.2–4.0 kHz` — lower spectral centroid than `/x/`!).
   - Make `雨(yǔ)` unmistakable high-front rounded `/y/` (`F1=280, F2=2000, F3=2360`), `慢(màn)`×2 strong bilabial `/m/` murmur + wide `/a/` + `/n/`, `落(luò)` crisp `/l/` + `/u-o/`, `市(shì)` distinct retroflex apical `[ʅ]` (`F1=380, F2=1420, F3=2150`), `灯(dēng)` crisp `/d/` burst + `/ɤŋ/`, `火(huǒ)` soft `/h/` + `/u-o/`, and add natural subtle Mandarin tone inflections (`±0.7–1.1` semitones at onset/tail while anchoring vowel centers on exact MIDI `[60,62,64,62,60,57 | 60,62,64,67,64,57]`)!

Verify `ast_audit`, shape `(513, 1501)`, finite, zero high-frequency drum streaks during singing, and exact Key/BPM/Pitch before replying!
```

---

## Section: `exp6_zh_songs_r2`

### ZH-1 《月照山川》 — R2 Final Revision
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T19:14:48Z`

```markdown
HUGE win on pYIN pitch lock in R1 of ZH-1 **《月照山川》**: **`Pitch MAE = 0.0 cents, Melody r = 1.000`** (down from `1200 c`!), **`D major (r=0.859)`**, **`83.3/84 BPM`**, **`+9.9 dB` vocal pocket**!

Look at what happened to Whisper in R1 vs. R0 — super easy to diagnose and fix to **10/10 (100% verbatim!)** in Round 2:
- R0 Whisper: **`明月照山川,青春如梦来。`** (`明月照山川` was 5/5 = 100% verbatim! `梦来` 100%!)
- R1 Whisper: **`明月正生穿幸福如梦来`** (pYIN fixed to `0.0 c`, but boosting `H1 (F0)` by `+6 to +8 dB` made `H1` overpower the open `/a/` `F1/F2` formants on `照, 山` -> heard as `正生`, and softened `/q/` on `清` -> heard as `幸`, and `/ɤŋ/` on `风` sounded too rounded -> `福`!).

Now write final Round 2 (`zh1_guofeng_moon__r2.py`) at:
`<REPO_ROOT>/results/exp6_zh_vocal_songs/code/zh1_guofeng_moon__r2.py`

Apply these exact surgical tweaks to get **BOTH `0.0 c / r=1.000` pYIN AND `10/10 = 100%` verbatim `'明月照山川，清风入梦来'`**:
1. **Rebalance `H1 (F0)` vs. `F1/F2/F3` Formants**:
   - Keep your `-15 dB` sub-octave accompaniment ducking in `162–330 Hz` (that's what solved pYIN!), and **dial back the extra `H1` boost by `-3.5 to -4.5 dB`** while **lifting `F1/F2/F3` formant peaks (`650–3200 Hz`) back up to R0's bright, open levels**! That way `H1` still wins pYIN at `0.0 c / r=1.000` (because the `162–330 Hz` floor is empty!) while open `/a/` vowels on `照(zhào), 山(shān), 川(chuān)` shine unmistakably bright!
2. **Restore `明月照山川` to 5/5 verbatim**:
   - `照` (`3.08–3.92 s`): crisp `35 ms` closure + `/zh/` burst (`2.3–4.0 kHz`) + bright, wide open `/a/` (`F1=820, F2=1260`) -> rounded `/u/` (`F1=350, F2=760`) + Tone-4 fall!
   - `山` (`3.92–4.76 s`): crisp `/sh/` (`2.3–4.1 kHz`) + **wide bright open `/a/` (`F1=820, F2=1300`, strong `F1/F2` energy so it NEVER sounds like `/ɤ/` `生`!)** -> clean `/n/` coda!
   - `川` (`4.76–5.60 s`): crisp `35 ms` closure + aspirated `/ch/` (`2.3–4.3 kHz`) + clear `/u/ -> /a/ (F1=800, F2=1280) -> /n/`!
3. **Lock `清风入梦来` to 5/5 verbatim**:
   - `清` (`6.20–7.04 s`): **`45 ms` clean silent stop closure + sharp crisp burst + strong aspirated palatal `/q/` (`3.5–6.2 kHz`)** so Whisper unmistakably hears affricate `/q/` (`清`, NEVER fricative `/x/` `幸`!), followed by razor-sharp `/i/` (`F1=290, F2=2320`) + velar nasal `/ŋ/` coda (`-ng`, low `F2 ~ 950–1100 Hz` resonance at coda!).
   - `风` (`7.04–7.88 s`): soft diffuse `/f/` (`1.8–6.0 kHz`, NO burst!) -> **bright unrounded mid-central `/ɤ/` (`F1=560, F2=1220, F3=2550` — keep F2 clearly above 1150 Hz so it NEVER sounds like `/u/` `福`!)** -> distinct velar nasal `/ŋ/` coda (`F1=280, F2=1000`, `220 ms` clear nasal tail so Whisper hears `-eng` `风` instead of `-u` `福`!)!
   - `入` (`7.88–8.72 s`): voiced retroflex `/r/` (`F3=1650 Hz`) -> tight `/u/` (`F1=310, F2=700`) with a crisp Tone-4 fall (`69.0 -> 67.2` in the second half — clear falling Tone 4 distinguishes `入 rù` from Tone-2 `如 rú`!)!
   - Keep `明`, `月`, `梦`, `来` rock-solid!

Verify `ast_audit`, shape `(513, 1501)`, finite, Key `D major`, `83–84 BPM`, AND local YIN/pYIN pitch (`<15 c, r>=0.99`, zero octave drops!) before returning!
```

### ZH-2 《星光照亮黑夜》 — R2 Final Revision
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T19:14:48Z`

```markdown
SENSATIONAL Round-1 breakthrough on ZH-2 **《星光照亮黑夜》**!!
Look at your 4090 Whisper-large-v3 (`language="zh"`) full-mix result:
- **Whisper**: **`'心光照亮黑夜我在等你回来'`** vs. Target **`'星光照亮黑夜，我在等你回来'`**!!
- **11/12 EXACT HANZI (92% recall, 8% CER) — LITERALLY 1 SINGLE CHARACTER (`心 xīn` -> `星 xīng`) AWAY FROM 12/12 = 100% PERFECTION!!**
- **Composite = `96.2/100`**, **Key = `C major` (`r=0.853`)**, **BPM = `89.3/88`**, **Pitch MAE = `0.0 cents`**, **Melody `r = 1.000`**, **Pocket = `+12.8 dB`**!

Now write final Round 2 (`zh2_mandopop_piano__r2.py`) at:
`<REPO_ROOT>/results/exp6_zh_vocal_songs/code/zh2_mandopop_piano__r2.py`

Apply ONE ultra-surgical micro-polish while **keeping syllables 2–12 (`光照亮黑夜我在等你回来`) AND the accompaniment/key/BPM/pitch 100% UNCHANGED**:
- **Fix ONLY Syllable 1: `星 (xīng, 1.40–2.10 s)` (`心 xīn` -> `星 xīng`)**:
  - Whisper heard `xīn` (alveolar `-n`) instead of `xīng` (velar `-ng`).
  - Keep the exact `/x/` initial and `/i/` nucleus (`F1=290, F2=2320 Hz`), and modify ONLY the final `220 ms` nasal coda (`1.85–2.07 s`) to give a **classic velar nasal `/ŋ/` transition**: glide `F2` smoothly **downward** from `2320 Hz` toward `1150–1250 Hz` (velar pinch where `F2` drops and approaches low `F3 ~ 2300 Hz`, whereas alveolar `/n/` keeps `F2` high at `1750–1900 Hz`!) + strong low velar nasal murmur (`260–320 Hz`) + clear nasal antiformant notch around `1550–1850 Hz`!
  - Also keep `星`'s Tone 1 flat and steady on `64.0` (`E4`) with crisp onset into `光 (guāng)` so Whisper's language model + acoustic model locks immediately onto **`星光照亮黑夜，我在等你回来`** (`12/12 = 100%`)!
  - DO NOT disturb syllables 2–12 (`光照亮黑夜我在等你回来`) which are ALREADY 11/11 = 100% verbatim!

Verify `ast_audit`, shape `(513, 1501)`, finite, and unchanged `C major / 88 BPM / 0.0 c` pitch before returning!
```

### ZH-3 《小雨慢慢落下》 — R2 Final Revision
- **Model**: `gemini-4-neon (Antigravity self subagent)`
- **Timestamp (UTC)**: `2026-12-05T19:14:48Z`

```markdown
HUGE Round-1 breakthrough on ZH-3 **《小雨慢慢落下》**!!
Look at your 4090 Whisper-large-v3 (`language="zh"`) full-mix result:
- **Whisper**: **`'小雨慢慢落下城市正复闪烁'`** vs. Target **`'小雨慢慢落下，城市灯火闪烁'`**!!
- **10/12 EXACT HANZI (83% recall, 17% CER) — Phrase 1 (`小雨慢慢落下`) is ALREADY `6/6 = 100% VERBATIM`, and `城市 __ 闪烁` is `4/6`!! ONLY 2 characters (`灯火` -> heard as `正复`) away from `12/12 = 100%`!!**
- **Composite = `92.2/100`**, **Key = `A minor` (`r=0.778, margin=0.164`)**, **BPM = `96.2/96`**, **Pitch MAE = `0.0 cents`**, **Melody `r = 1.000`**, **Pocket = `+14.9 dB`**!

Now write final Round 2 (`zh3_citypop_rain__r2.py`) at:
`<REPO_ROOT>/results/exp6_zh_vocal_songs/code/zh3_citypop_rain__r2.py`

Keep **Phrase 1 (`小雨慢慢落下`)**, **`城市`**, **`闪烁`**, and your exact **A minor / 96 BPM / 0.0c** accompaniment **100% UNCHANGED**, and apply ONLY these two surgical fixes on Syllables 9 & 10 (`灯` and `火`):
1. **Fix Syllable 9: `灯 (dēng, 7.60–8.30 s)` (heard as `正 zhèng`!)**:
   - Why Whisper heard `zhèng`: the initial release had too much noisy mid-high frication (`2.2–4.2 kHz`), mimicking retroflex affricate `/zh/`!
   - Fix: Paint a **clean `48 ms` silent stop closure** (`7.60–7.648 s`), followed by an **ultra-short, crisp `14 ms` unaspirated alveolar plosive burst `/d/`** (`7.648–7.662 s`, focused sharply at `3.2–4.8 kHz`, ZERO lingering frication or aspiration tail!), launching IMMEDIATELY into a steady flat Tone-1 **`/ɤ/` (`F1=510, F2=1200, F3=2550 Hz`) -> rich velar nasal `/ŋ/` coda (`F1=280, F2=1020 Hz`)** locked rock-steady on `64.0` (`E4`, Tone 1 flat — NO Tone-4 fall that made it sound like `正 zhèng`!)!
2. **Fix Syllable 10: `火 (huǒ, 8.30–9.00 s)` (heard as `复 fù`!)**:
   - Why Whisper heard `fù`: `/h/` had too much diffuse high-frequency energy (`>3 kHz`, sounding like labiodental `/f/`!) and `/o/` was too closed/high (`F1` too low, sounding like `/u/`!), with a falling contour (`fù` Tone 4) instead of Tone 3!
   - Fix: Paint a **distinct velar/glottal breathy `/h/` (`8.32–8.40 s`) concentrated LOW at `0.9–2.4 kHz` (peak `1.5 kHz`, ZERO energy above `3.2 kHz` so it NEVER sounds like `/f/`!)**, gliding clearly from brief `/u/` (`F1=350, F2=760`, `8.40–8.49 s`) into a **wide, open, resonant rounded `/o/` (`F1=590–640 Hz, F2=960–1020 Hz, F3=2450 Hz`, `8.49–8.95 s`)** with a clear **Tone-3 low dip (`-0.85` semitone dip in early vowel returning smoothly to `67.0` `G4` core, NO Tone-4 fall!)**!

DO NOT touch the 10 already-verbatim characters (`小雨慢慢落下`, `城市`, `闪烁`)! Verify `ast_audit`, shape `(513, 1501)`, finite, and unchanged `A minor / 96.2 BPM / 0.0 c` pitch before returning!
```

