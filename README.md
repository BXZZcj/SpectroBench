<div align="center">

# SpectroBench

### Can Vision-Language Models Read and Draw Voice?

<p>
  <strong><a href="https://bxzzcj.github.io/">Jie Chu</a></strong><sup>1,2</sup>,
  <strong><a href="https://yingwen.io/en/">Ying Wen</a></strong><sup>1,2</sup>,
  <strong><a href="https://scholar.google.com/citations?user=Zt1WFtQAAAAJ&amp;hl=en">Muning Wen</a></strong><sup>1</sup>
  <br>
  <sup>1</sup> Shanghai Jiao Tong University &nbsp;·&nbsp; <sup>2</sup> Shanghai Innovation Institute
</p>

<a href="https://arxiv.org/abs/2612.15377"><img src="https://img.shields.io/badge/arXiv-2612.15377-b31b1b" alt="arXiv: 2612.15377"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-2ea44f" alt="MIT License"></a>
<a href="#-license"><img src="https://img.shields.io/badge/Data-see%20License-lightgrey" alt="Data license"></a>
<img src="https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB?logo=python&logoColor=white" alt="Python">

</div>

## 🎧 Songs drawn by language models

> <img width="692" height="29" alt="No synthesizer, no audio library, no audio model. Only paint." src="https://github.com/user-attachments/assets/9c7d2110-02d5-401f-a205-e9b5c5568f7b">
>
> Each piece below was made by a language model that wrote
> Python code returning a **spectrogram**, a picture of sound with time from left to right and pitch from bottom
> to top. The picture in each video is exactly the array the model drew. The sound is that picture turned into
> audio with the Griffin-Lim algorithm, and nothing else.

<table>
<tbody>
<tr>
<td width="50%" valign="top">

**01 · Moonlit Bamboo**

https://github.com/user-attachments/assets/e8bbcd3e-4da2-4e03-91b4-7d6f0fc62c00

<sub>Gemini 4 Neon · Chinese pentatonic · 8 s · <a href="casestudy/instrumental/code/gemini-4-neon__orig_moonlit_pentatonic.py">code the model wrote</a></sub>

</td>
<td width="50%" valign="top">

**02 · Midnight Jazz Waltz**

https://github.com/user-attachments/assets/9bf49162-82fb-4af8-90c1-00d5f5a24598

<sub>Gemini 4 Neon · jazz waltz in 3/4 · 8 s · <a href="casestudy/instrumental/code/gemini-4-neon__orig_jazz_waltz.py">code the model wrote</a></sub>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**03 · Nocturne in D minor**

https://github.com/user-attachments/assets/e1bd07b8-5d91-465b-87cf-0adb49fc7fa1

<sub>Claude Opus 5.5 · lo-fi synthwave · 8 s · <a href="casestudy/instrumental/code/claude-opus-5-5__orig_nocturne_dminor.py">code the model wrote</a></sub>

</td>
<td width="50%" valign="top">

**04 · Starlight**

https://github.com/user-attachments/assets/7b44a5c9-41e9-4f0e-89c6-e1837b5039ed

<sub>Gemini 4 Neon, revised twice with a visual critic · synth ballad · 12 s · <a href="casestudy/songs/code/song1_synth_ballad__vlm_r2.py">code the model wrote</a></sub>

<p><em>“Starlight shines so bright, stay with me tonight”</em><br>
<sub>Whisper hears every word.</sub></p>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**05 · Blue Rain**

https://github.com/user-attachments/assets/7b0f32fc-7f3e-424f-9676-fcdd65637c1e

<sub>Gemini 4 Neon, revised twice with a visual critic · blues · 12 s · <a href="casestudy/songs/code/song3_blues_jazz__vlm_r2.py">code the model wrote</a></sub>

<p><em>“Blue rain falls so slow, sing a sweet song”</em><br>
<sub>Whisper hears 8 of the 9 words: “The rain falls so slow. Sing a sweet song.”</sub></p>

</td>
<td width="50%" valign="top">

**06 · 星光 · Starlight**

https://github.com/user-attachments/assets/dc94827d-2150-47ac-b982-994ef3e7a8bb

<sub>Gemini 4 Neon, revised twice with a metric critic · Mandarin piano pop · 12 s · <a href="casestudy/songs_zh/code/zh2_mandopop_piano__r2.py">code the model wrote</a></sub>

<p><em>“星光照亮黑夜，我在等你回来” · Starlight lights up the night, I am waiting for you to come back</em><br>
<sub>Whisper hears 11 of the 12 characters.</sub></p>

</td>
</tr>
</tbody>
</table>

<sub>The same pieces, with their spectrograms and audio players, are also on the <a href="https://BXZZcj.github.io/SpectroBench/">demo page</a>. How the critics work is described in Section 7 of the paper.</sub>

## 🔍 Overview

<p align="center">
  <img src="docs/overview.png" width="100%" alt="SpectroBench tests two abilities, Read and Draw">
</p>

> **TL;DR** Any sound can be shown as a spectrogram, a picture in which time runs from left to right, pitch runs
> from bottom to top and loud parts are dark. SpectroBench asks whether general vision-language models (VLMs) can
> **read** such pictures, saying what was spoken or played, and **draw** them, writing code that paints the
> spectrogram of a requested word, phrase or melody, which we then play back as audio. The benchmark has
> **400 Read items and 100 Draw items**. Every item, prompt, model answer and scoring script is released. Audio
> made with Apple system voices is not redistributed and is generated locally with one command.

## ✨ Highlights

<table>
<tr>
<td width="33%" valign="top">

**👀 VLMs can read audio from spectrograms**

With ten options, the four strongest models we test pick the spoken word 64% to 76% of the time, against 6% to
10% when the same question is asked without the picture. With no options they still name 6% to 11% of the words.

</td>
<td width="33%" valign="top">

**🎨 VLMs can draw audio, more reliably than they read it**

On phrases of two to five words, the same models recover 9% to 12% of the words when reading, while a speech
recognizer hears 47% to 77% of the words they draw. Every note of every drawn melody is in tune.

</td>
<td width="33%" valign="top">

**🛡️ Leak-free by design**

Options never sit around the answer, images carry no waveform, file names carry no information, and every option
question is also asked without the picture. Drawings are checked so that no audio library or Fourier transform is used.

</td>
</tr>
</table>

## 📑 Contents

- [Installation](#-installation)
- [Quick start](#-quick-start)
- [The benchmark](#-the-benchmark)
- [Evaluating a model](#-evaluating-a-model)
- [Leaderboard](#-leaderboard)
- [Reproducing the paper](#-reproducing-the-paper)
- [Case studies: music and songs](#-case-studies-music-and-songs)
- [Rebuilding the dataset](#-rebuilding-the-dataset)
- [Repository layout](#-repository-layout)
- [Citation](#-citation)
- [License](#-license)

## 🛠 Installation

```bash
git clone https://github.com/BXZZcj/SpectroBench.git
cd SpectroBench
python -m venv .venv && source .venv/bin/activate

pip install -r requirements.txt          # reading, drawing sandbox and scoring
python -m unittest discover tests        # checks the drawing sandbox on CPU

pip install -r requirements-asr.txt      # optional: Whisper and wav2vec 2.0, to score new drawings

python dataset/synthesize_local.py       # macOS only: generates the audio and images of R2, R3 and R4_001 to R4_050
```

> [!IMPORTANT]
> `data/` ships the audio and images of R1 (real recordings from Common Voice), R4_051 to R4_100 (chords and
> melodies synthesized with NumPy) and all Draw targets. R2, R3 and the Mandarin tone items R4_001 to R4_050 were
> synthesized with Apple system voices, whose license does not allow redistribution. Because a spectrogram can be
> turned back into audio, their images are not shipped either. `dataset/synthesize_local.py` recreates both on a
> Mac from the item list with the original settings. On our machine 204 of these 250 items came out bit-identical
> to the originals (100% of the 30 Tingting tone items, 94% of R2, 80% of R3). The rest are the same words in the
> same voice, but not identical audio, because some voices differ between macOS versions. Scoring the released
> model answers needs none of these files.

## 🚀 Quick start

Recompute every score in the paper from the released model answers. This needs no API key and no GPU.

```bash
bash scripts/reproduce_tables.sh        # writes outputs/summary.json and prints the reading table
```

Load the items in Python:

```python
import json
items = json.load(open("data/manifests/spectrobench_500.json"))
item = next(x for x in items if x["id"] == "R1_001")
print(item["prompt_mc10"])              # the question shown with data/pngs/R1/R1_001.png
print(item["ground_truth_word"])        # draw
```

## 🧩 The benchmark

In **Read** tasks a model sees only a spectrogram image and answers in text. In **Draw** tasks a model writes one
Python function that returns the spectrogram as a 513 × T array of loudness values in dB, one row per pitch from
0 to 8 kHz and one column per 8 ms. The function may use only `numpy` and `math`. We turn the array into audio with
96 iterations of Griffin-Lim and score what can be heard.

| Task | What the model does | Items | Source | Score |
|---|---|---:|---|---|
| **R1** Real words | name a word spoken by a real person, first with no options, then among ten | 100 | Common Voice 17.0, 100 words, 100 speakers. Shipped | exact word |
| **R2** Made-up words | choose among four made-up words that form a 2 × 2 grid of sounds | 100 | macOS voices, 4 speakers. Generated locally | exact option |
| **R3** Phrases | transcribe an unpredictable phrase of 2 to 5 words | 100 | macOS voices, 4 speakers. Generated locally | word error rate, whole phrase |
| **R4** Tones and music | label 4 Mandarin tones (50), a chord type (25) or the notes of a melody (25) | 100 | tones: macOS voices, generated locally. Chords and melodies: NumPy, shipped | per tone, per chord, per note |
| **D1** Draw a word | draw a spoken English word | 60 | 20 each of 1, 2 and 3 syllables | exact transcript, two recognizers |
| **D2** Draw a phrase | draw a phrase of 2 to 5 words | 20 | 5 per length | word error rate, two recognizers |
| **D3** Draw a melody | draw a melody of 4 to 16 notes | 20 | random notes from G3 to F♯5 | notes within half a semitone |

<details>
<summary><b>Design choices and the controls behind them</b></summary>

| Choice | Why |
|---|---|
| Wrong options form a symmetric 2 × 2 grid (R2) and are length matched (R1) | when wrong options are one-sound edits of the answer, the answer sits at the center and can be found without the picture. In our pilot, two models found it in 7 and 8 of 10 questions with no picture |
| No waveform strip | a waveform shows only loudness over time. Alone it let a model answer 21 of 30 pilot questions from word rhythm |
| Every option question is asked again without the picture | 225 extra prompts per model measure what the options alone give away |
| Recordings kept only if two recognizers transcribe them correctly | removes unclear recordings before any VLM sees them |
| Two speech recognizers for drawings | Whisper-large-v3 tends to turn unclear sound into a common word, wav2vec 2.0 spells what it hears letter by letter. We report both and the words both get right |
| Shuffled-row control | shuffling the rows of a drawing keeps every mark but scrambles the pitch. Whisper and wav2vec 2.0 then hear 0 of 79 target words, against 27 and 28 before shuffling |
| Real-recording ceiling | real recordings sent through the same conversion are heard 99 of 100 times by Whisper and 90 by wav2vec 2.0 |
| No public and held-out split | as in comparable benchmarks, all 500 items are released |

</details>

<details>
<summary><b>Manifest fields</b></summary>

`data/manifests/spectrobench_500.json` holds one record per item. Paths are relative to `data/`.

| Field | Meaning |
|---|---|
| `id`, `task`, `subtask` | item identifier such as `R1_001`, task `R1` to `D3`, and difficulty bucket |
| `png`, `wav` | the image shown to the model and the audio it was made from. For R2, R3 and R4_001 to R4_050 they appear after running `dataset/synthesize_local.py` |
| `prompt`, `prompt_open`, `prompt_mc10`, `prompt_text_only`, `prompt_mc10_text_only` | the exact prompts |
| `ground_truth`, `ground_truth_word`, `ground_truth_mc10` | the answer |
| `options`, `options_mc10` | answer options of multiple-choice items |
| `speaker`, `cv_clip`, `accent`, `gender` | R1 only. Anonymized speaker code and the Common Voice clip name |
| `voice` | synthetic voice for R2 to R4 |
| `notes`, `note_durs` | melody notes and durations for R4 melodies and D3 |
| `ceiling_gl_wav`, `ceiling_wav` | the same audio after the Griffin-Lim round trip, for the ceiling |
| `dual_asr_exact`, `whisper_ceiling_hyp`, `wav2vec2_ceiling_hyp` | recognizer check of the original recording |

</details>

## 🧪 Evaluating a model

API keys are read only from environment variables. Endpoints default to the official APIs.

```bash
cp .env.example .env      # fill in the keys you need. .env is ignored by Git
set -a; source .env; set +a
bash scripts/evaluate_model.sh gpt-6.2-astra
```

The script runs four steps, each of which can also be run alone.

| Step | Module | Output |
|---|---|---|
| 1. Query the model, 825 calls, resumable | `spectrobench/run_eval.py`, `spectrobench/api.py` | `outputs/<model>/model_outputs/<model>.jsonl` |
| 2. Check and run each drawing, convert it to audio | `spectrobench/score_drawing.py --action synth`, `spectrobench/sandbox.py` | painted WAVs, `draw_exec.json` |
| 3. Transcribe the drawn speech | `spectrobench/asr.py` (CUDA, Apple MPS or CPU) | `draw_asr_results.json` |
| 4. Score reading and drawing | `spectrobench/score_drawing.py --action aggregate`, `spectrobench/score_all.py` | `summary.json` |

To add a model, add an entry to `MODEL_CONFIGS` in `spectrobench/api.py`. The backends cover OpenAI-style streaming,
Anthropic-style streaming, the Gemini `v1beta` interface and the Claude Code command line.

## 🏆 Leaderboard

Scores from the paper, recomputed by `scripts/reproduce_tables.sh`. Read columns are accuracy except phrase word
error rate (lower is better, can exceed 100%). Draw columns give the share of the 60 drawn words heard exactly by
Whisper, by wav2vec 2.0 and by both, the phrase word error rate under Whisper, and drawn melody notes in tune out of 200.

| Model | Real word, 10 options | Real word, no options | Made-up word | Phrase WER ↓ | Tones | Chords | Melody | Draw word, Whisper / wav2vec 2.0 / both | Draw phrase WER ↓ | Draw melody |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemini 4 Neon\* | 76.0 | 11.0 | 72.0 | 97.1 | 79.0 | 100.0 | 100.0 | 61.7 / 50.0 / 35.0 | 32.9 | 200 |
| GPT-6.2 Astra | 73.0 | 6.0 | 68.0 | 92.3 | 66.5 | 100.0 | 100.0 | 56.7 / 56.7 / 30.0 | 22.9 | 200 |
| Gemini 4 Carbon\* | 71.0 | 6.0 | 61.0 | 98.6 | 70.5 | 96.0 | 100.0 | 51.7 / 50.0 / 33.3 | 58.6 | 200 |
| Claude Opus 5.5 | 64.0 | 6.0 | 58.0 | 95.1 | 70.0 | 96.0 | 100.0 | 61.7 / 55.0 / 38.3 | 31.4 | 200 |
| MiniMax-M3 | 26.0 | 0.0 | 40.0 | 105.1 | 51.0 | 64.0 | 95.3 | 3.3 / 1.7 / 0.0 | 97.1 | 199 |
| DeepSeek-V4 Vision | 26.0 | 0.0 | 36.0 | 111.7 | 51.0 | 24.0 | 55.8 | 10.0 / 5.0 / 1.7 | 101.4 | 180 |
| *Chance* | *10.0* | *·* | *25.0* | *·* | *25.0* | *25.0* | *·* | *·* | *·* | *·* |

\* Part of the Gemini runs went through a third-party relay that reports no reasoning tokens. On the questions we
could repeat through the native interface, the native model scored higher, so these two rows may understate the
models (paper, Appendix B). Differences among the four strongest models are mostly not significant.

<details>
<summary><b>Where each paper number is in the output</b></summary>

Keys are in `summary.json` under `models.<model>`.

| Paper number | Key |
|---|---|
| Real word with ten options, and without the picture | `reading.R1_mc10.acc`, `reading.R1_mc10_text_only.acc` |
| Real word with no options | `reading.R1_open.acc` |
| Made-up word, and without the picture | `reading.R2.acc`, `reading.R2_text_only.acc` |
| Phrase word error rate, whole phrases, share answered | `reading.R3.micro_wer`, `reading.R3.exact_k`, `reading.R3.valid_rate` |
| Tones, chords, melody notes | `reading.R4_tone.per_tone_acc`, `reading.R4_chord.acc`, `reading.R4_melody.per_note_acc` |
| Drawn words | `drawing.D1.whisper_exact_acc`, `drawing.D1.wav2vec2_exact_acc`, `drawing.D1.dual_exact_acc` |
| Drawn phrases | `drawing.D2.whisper_micro_wer`, `drawing.D2.wav2vec2_micro_wer` |
| Drawn melodies | `drawing.D3.notes_within_50c_k` |
| Code check and runs | `drawing.ast_zero_dsp_pass`, `drawing.exec_pass` |
| Shuffled-row control, real-recording ceiling | top-level `drawing_bounds` |

</details>

> [!NOTE]
> `results/` holds the exact scores reported in the paper. The released code fixes the order and seeds of the two
> lower controls, so recomputing them can shift their values slightly. The model scores are unaffected.

## 📊 Reproducing the paper

Every figure and table in the main text can be recreated from this repository. Numbers are computed from the
released files, never typed in by hand.

```bash
python paper/make_tables.py          # Tables 1 to 3, printed and written to outputs/tables.md
python paper/make_figures.py         # Figures 1 to 8, written to outputs/figures/
```

| Paper | Recreated from | Matches the paper |
|---|---|---|
| Table 1 · the 500 items | `data/manifests/spectrobench_500.json` | exactly |
| Table 2 · answers with no options | `results/model_outputs/` | exactly |
| Table 3 · the English songs | `paper/assets/songs/` measurements and judge rankings | exactly |
| Figures 1, 4, 5, 6, 7 | model answers, drawing code, transcripts, `paper/assets/` | pixel for pixel |
| Figure 8 · songs | `paper/assets/songs/` | pixel for pixel |
| Figure 3 · what a model sees | items generated by `dataset/synthesize_local.py` | pixel for pixel on our machine |
| Figure 2 · reading a spectrogram | as above, plus the phrase *see you soon* | 0.3% of pixels differ, because one macOS voice version differs |

Figures 2 and 3 show items synthesized with Apple system voices, so run `python dataset/synthesize_local.py` on a
Mac first. The drawn audio in Figures 1 and 6 is recreated from the released model code on the fly.

## 🎼 Case studies: music and songs

| Folder | What it holds | Original scripts |
|---|---|---|
| `casestudy/instrumental/` | the code each model wrote for three 8 s instrumental pieces, the measured key and tempo | `compose.py` asks Claude Opus 5.5 and Gemini 4 Carbon for the code, checks it, runs it and measures the audio |
| `casestudy/songs/` | the code of all 15 versions of the three English songs, the song plans, the visual critic reports | `engine.py`, `run_round.py` (runs each version, then the metric and visual critics), `measure.py` (Whisper, key, tempo, pitch), `judge_claude.py`, `judge_gpt.py` |
| `casestudy/songs_zh/` | the code and measurements of the three Mandarin songs | `engine.py`, `run_round.py`, `measure.py` |
| `casestudy/composition_prompts.*` | the 27 verbatim prompts given to the composer, Gemini 4 Neon | interactive, see below |
| `paper/assets/songs/` | the audio, measurements and judge rankings behind Table 3 and Figure 8 | |

**How the composer was run.** Gemini 4 Neon composed the three Neon pieces and every song, both the first drafts
and the revisions. It ran as an isolated subagent inside Google Antigravity, an agent coding environment: each
prompt asked it to write one pure NumPy file, and the files were then checked for audio libraries and Fourier
transforms and turned into sound with Griffin-Lim. This step was interactive, so there is no separate scheduling
script. Instead, all 27 prompts are released verbatim in `casestudy/composition_prompts.md` and `.json`: 3
instrumental drafts, the first drafts and both revisions of the 3 English songs, and the same for the 3 Mandarin
songs. Each revision prompt includes the critic feedback the composer received. Paths inside the prompts start
with `<REPO_ROOT>`, the project folder at the time. The pieces by Claude Opus 5.5 and Gemini 4 Carbon came from
the API calls in `casestudy/instrumental/compose.py`.

The critic that measures audio runs Whisper, a key finder and a tempo estimator on a separate machine reached over
ssh. Set `CRITIC_SSH_HOST`, `CRITIC_SSH_PORT`, `CRITIC_SSH_KEY` and `CRITIC_PYTHON` to use it. The music and song
audio is drawn with NumPy, so all of it can be shared.

## 🔁 Rebuilding the dataset

Most of SpectroBench is generated by rules, and the full construction is released in `dataset/`. The `data/` folder
already holds the result, so rebuilding is only needed to audit or extend it.

| Part | How it is made | Script |
|---|---|---|
| R1 real words | From Common Voice 17.0 `validated.tsv`, single-word recordings of dictionary words with 4 to 12 letters, at least 2 up votes and no down votes, excluding the 35 Speech Commands words and a list of names and interjections. One speaker per word and each speaker used once, with active speech between 0.2 and 2.2 s. This gives 167 candidates, which two recognizers filter before 100 are chosen with 34, 33 and 33 words of 1, 2 and 3 syllables. Ten-option sets are drawn from words of the same length | `extract_r1_commonvoice.py`, `finalize.py` |
| R2 made-up words | 50 vowel × onset and 50 onset × coda grids, answer positions balanced 25 per letter, options checked against a dictionary (16 of 400 still match an entry, such as *toys*), 4 voices | `build_synthetic.py` |
| R3 phrases | 204 candidate phrases from word lists, filtered by two recognizers, 25 kept per length | `build_synthetic.py`, `finalize.py` |
| R4 tones and music | Mandarin syllables in 4 tones with the pitch contour checked, chords of 6 qualities in random keys, random melodies from 12 semitones with mixed durations | `build_synthetic.py` |
| D1 to D3 targets | words and phrases disjoint from R1 and R3, random melodies | `build_synthetic.py` |
| Checks | counts, balance, overlaps, file names and SHA-256 | `verify.py` |

```bash
bash scripts/rebuild_dataset.sh /path/to/cv-corpus-17.0
```

The pilot material shown in the paper was made by the original scripts in `dataset/pilot/`:
`build_local_datasets.py` (the phrase *see you soon* and the C major scale), `build_real_speech.py` (the
Speech Commands recording of *six*) and `draw_pilot_canvases.py` (code-drawn pilot spectrograms such as Gemini's
C major scale).

To only recreate the items that are not shipped, run `python dataset/synthesize_local.py`, and add `--check` to
compare existing files with the SHA-256 list in `data/sources/local_synthesis_sha256.json`.

> [!IMPORTANT]
> Synthetic speech uses the macOS `say` voices (Samantha, Daniel, Karen, Moira, Tingting and Meijia), so
> `build_synthetic.py` runs only on macOS, and voices can differ slightly between macOS versions. The recognizer
> filter needs `requirements-asr.txt`; its released results in `data/sources/` let `finalize.py` run without it.
> The R1 extraction reads `/usr/share/dict/words`, so it should also run on macOS for the same word list. It
> prints how many of the 167 released candidates in `data/sources/r1_commonvoice_candidates.json` it reproduced.
> A rebuilt dataset matches the released one item for item, but the audio may not be bit-identical.

## 📁 Repository layout

```
SpectroBench/
├── spectrobench/                 # evaluation
│   ├── api.py                  #   model clients, keys from the environment
│   ├── run_eval.py             #   resumable runner, one JSONL per model
│   ├── render.py               #   spectrogram renderer used for every image
│   ├── sandbox.py              #   code check, drawing execution, Griffin-Lim, shuffled control, melody scoring
│   ├── score_drawing.py        #   runs drawings and aggregates drawing scores
│   ├── asr.py                  #   Whisper-large-v3 and wav2vec 2.0 transcription
│   ├── asr_parallel_cpu.py     #   the same, split across CPU processes
│   ├── score_all.py            #   all scores, 95% Wilson intervals, McNemar tests
│   └── human_audit.py          #   blind listening sheet for drawn speech
├── dataset/                    # construction: extract_r1_commonvoice, build_synthetic, finalize, verify,
│   │                           #   synthesize_local for the items that are not shipped
│   └── pilot/                  #   original scripts of the pilot material shown in the paper
├── data/
│   ├── manifests/spectrobench_500.json
│   ├── pngs/{R1,R4}/           # shipped images. R2, R3 and R4_001 to R4_050 are generated locally
│   ├── wavs/                   # shipped audio and Griffin-Lim ceilings, same scope
│   └── sources/                # candidate lists and recognizer filter results used by finalize.py
├── results/
│   ├── model_outputs/          # 6 models × 825 raw answers, including reasoning text and drawing code
│   └── *.json                  # drawing execution, transcripts, ceilings, dataset audit, summary
├── paper/                      # make_figures.py, make_tables.py and the assets they need
├── casestudy/                  # instrumental pieces, English and Mandarin songs, the code the models wrote,
│                               #   and the composer prompts
├── scripts/                    # reproduce_tables, evaluate_model, rebuild_dataset, make_demo_videos
├── tests/                      # CPU tests of the drawing sandbox
└── docs/                       # demo page (index.html), showcase audio and figures used in this README
```

## 📝 Citation

If you find SpectroBench useful, please cite:

```bibtex
@misc{spectrobench2026,
  title         = {SpectroBench: Can Vision-Language Models Read and Draw Voice?},
  author        = {Chu, Jie and Wen, Ying and Wen, Muning},
  year          = {2026},
  eprint        = {2612.15377},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.15377}
}
```

## 📄 License

The code is released under the [MIT License](LICENSE).

The R1 recordings come from [Common Voice 17.0](https://commonvoice.mozilla.org), released under CC0-1.0. Speaker
identifiers are replaced by anonymous codes. The audio and images of R2, R3 and R4_001 to R4_050 are not
distributed, because they were made with Apple system voices, whose license does not permit public sharing or
redistribution. Users generate them locally under their own macOS license. The recording of *six* in `paper/assets/` comes
from Speech Commands (Warden, 2018), released under CC BY 4.0. All other data, including the shipped
audio and images, the item list, prompts and model outputs, is released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
