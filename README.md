# Child Speech

Two pieces of the same project: an audio preprocessing chain that turns raw
child speech recordings into a clean training corpus, and a speaker
diarization step feeding a child/adult classifier.

Started before May 2025, last worked on 19 June 2025, picked back up
7 September 2026.

**Companion notes:** [ToDo.md](ToDo.md) is what is left.
[Mistakes.md](Mistakes.md) is every problem found and how it was resolved.

## What this is for

The corpus is 222 recordings of children narrating a picture story about a
frog, a dog and a boy. Filenames are the transcripts, so
`the boy is asleep .wav` contains exactly that sentence. Clips run 1.1 to 13.0
seconds, 4.23 seconds on average, 15.7 minutes in total.

Two things are being built on top of it. The preprocessing chain makes the
audio uniform enough to train on: same sample rate, same loudness, background
noise suppressed, silence removed. The diarization side takes a longer
recording of a session, splits it by speaker, and labels each speaker as the
child or the adult, so that future sessions can be segmented without anyone
listening through them by hand.

## Status

| Piece | State |
| --- | --- |
| Preprocessing chain | Working. 222 clips, 15.7 min, mean 4.23 s |
| Project size | 273 MB, down from 2.2 GB |
| Diarization | Working, and runs offline from the local model cache |
| Child training class | 222 clips ready in `After Encoding/dataset/child` |
| Adult training class | **Missing. Nothing in this project supplies it** |
| Classifier | Not trained. Blocked on the adult class |

## Layout

```
README.md                   this file
ToDo.md                     what is left
Mistakes.md                 problems found, and their fixes

Final Diarization/          audio preprocessing
  child/                    222 raw clips, 44.1 kHz. Filenames are transcripts
  3in1.py                   the chain: noise -> vad -> loudness
  child_v2_step1_noise/       its intermediates
  child_v2_step2_speech/
  child_v2_final/           its output, 16 kHz, -23 LUFS
  backgroundCleaning.py     stage 1 on its own: child -> child_v2_step1_noise
  speech_detection.py       stage 2 on its own: -> child_v2_step2_speech
  loudnessNormalization.py  stage 3 on its own: -> child_v2_final
  plot_waveforms.py         before/after waveform plot for one file

DiarizationYENİİİ/          speaker work
  voices/clean_9m.WAV       9 min 53 s recording, 48 kHz
  voices/FINAL.wav          31 s recording, 16 kHz
  loudness_normalized_audio/  both, normalised
  diarization/
    diarization.py          pyannote speaker-diarization-3.1
    test_audios/            13 short reference clips
  After Encoding/
    build_dataset.py        fills dataset/, preps the test segments
    interpreting.py         WavLM embeddings -> logistic regression
    acoustic_age.py         F0 + formant profiler for triaging recordings
    dataset/child/          222 clips
    dataset/adult/          empty; README.md says what is needed
    test/test_model.py      runs the trained model over the test segments
    test/segments/          12 diarized segments from FINAL.wav
    test/segments_prepped/  same, preprocessed to match training audio
```

## How the pieces work

**Preprocessing.** `3in1.py` holds the whole chain, and
`backgroundCleaning.py`, `speech_detection.py` and `loudnessNormalization.py`
are per-stage entry points that import its functions, so a single stage can be
redone without the settings drifting from the full run. It loads each clip at
16 kHz mono, runs
stationary noise reduction at `prop_decrease=0.75`, gates non-speech to
silence with Silero VAD, then normalises to -23 LUFS with a `tanh` soft clip
in place of a limiter. Each stage writes to its own folder so the chain can be
inspected at any point.

**Diarization.** `diarization.py` runs pyannote's speaker-diarization-3.1 over
a recording with `num_speakers=2`, drops turns shorter than 0.5 s, and writes
one wav per turn named `NNN_SPEAKER_XX_start_end.wav`.

**Classification.** `interpreting.py` mean-pools WavLM base-plus hidden states
into one 768-dimensional vector per clip and fits a standardised logistic
regression on top. `test_model.py` applies the result to the diarized
segments and writes per-file probabilities to `test_results.csv`.

**Triage.** `acoustic_age.py` profiles a folder on F0 and LPC formant
dispersion against the child corpus. Dispersion tracks vocal tract length, so
it separates children from adults where F0 alone cannot.

## Order to run things

```bash
# 1. corpus
python3 "Final Diarization/3in1.py"

# 2. dataset (will report the adult class as blocked)
python3 "DiarizationYENİİİ/After Encoding/build_dataset.py"

# 3. train, once dataset/adult has recordings
python3 "DiarizationYENİİİ/After Encoding/interpreting.py"

# 4. inference over the diarized segments
python3 "DiarizationYENİİİ/After Encoding/test/test_model.py"
```

Diarization is separate and needs no token, because every pyannote checkpoint
is already in the local Hugging Face cache:

```bash
HF_HUB_OFFLINE=1 python3 "DiarizationYENİİİ/diarization/diarization.py"
```

Without `HF_HUB_OFFLINE=1` the script reads a token from the `HF_TOKEN`
environment variable. Never put a token in the source.

To check what a folder of new recordings actually contains:

```bash
python3 "DiarizationYENİİİ/After Encoding/acoustic_age.py" /path/to/folder
```

## What was done on 7 September 2026

The project had been sitting for two months with no notes. This pass was about
making it runnable again and writing down what it does.

**Fixed and verified**

- Removed two Hugging Face tokens from `diarization.py`; the script now reads
  `HF_TOKEN` from the environment.
- Replaced the absolute `Desktop/` paths in all six scripts with paths derived
  from `Path(__file__)`.
- Rewrote the preprocessing chain with the stages in the right order and
  re-ran it over all 222 clips. Spectral distance to the raw audio fell from
  23.55 dB to 5.49 dB. The rewrite keeps the name `3in1.py`; the old version
  was deleted once its behaviour was written up in Mistakes.md.
- Lowered `prop_decrease` from the default 1.0, which was destroying speech at
  54.52 dB of distortion, to 0.75.
- Confirmed pyannote 4.0.4 compatibility. The installed version returns
  `DiarizeOutput.speaker_diarization`, which is what the script already reads,
  and every checkpoint is cached locally so diarization runs offline.
- Moved the 1.9 GB Windows virtual environment out of the project, then
  deleted the v1 chain's three output folders once the v1-to-v2 comparison was
  written up. Total size went from 2.2 GB to 273 MB.
- Revoked the exposed Hugging Face credentials. One token was found in the
  account and revoked; the second did not appear there, so it had already
  expired or been deleted.
- Built `dataset/child` with the 222 processed clips and preprocessed the test
  segments to match, so training and inference audio are treated the same.
- Added guards: both scripts now fail early with a message naming the fix,
  instead of loading WavLM first and erroring afterwards.
- Added `speakers.csv` support for grouped splitting, an embedding cache, and
  balanced class weights.
- Rewired the three standalone stage scripts to import `3in1.py` and write
  into its folders. Running them in sequence reproduces the full chain byte for
  byte across all 222 files.
- Wrote `acoustic_age.py`, `build_dataset.py`, and these notes.

**Established but not fixed**

- There is no adult speech anywhere in this project. See below.
- The train/test split still leaks speakers, and nobody has listened to the
  new corpus. Both are in ToDo.md.

Every problem found, including the ones still open, is written up in
[Mistakes.md](Mistakes.md).

## Why the chain was reordered

`3in1.py` ran the voice activity detector first, zeroing every non-speech
sample, then handed the result to `noisereduce`. `noisereduce` estimates its
stationary noise profile from the signal itself, so an input that was half
digital silence produced a wrong profile and the filter cut into the speech.

Measured on ten random files as the root-mean-square log-spectral distance
between the processed speech and the raw speech:

| Chain | Distance to raw |
| --- | --- |
| old `3in1.py`, vad then noise | 23.55 dB |
| current `3in1.py`, noise then vad | 5.49 dB |

The v1 output folders were deleted on 7 September 2026 now that this
comparison is on record. The raw `child/` corpus is untouched, so the old
chain can be re-run if the numbers ever need checking again.

The second fix was `prop_decrease`. The library default of 1.0 buys
signal-to-noise ratio by destroying speech. Swept over twelve files:

| prop_decrease | Distortion | SNR gain |
| --- | --- | --- |
| 0.70 | 2.98 dB | +3.90 dB |
| **0.75** | **3.63 dB** | **+6.67 dB** |
| 0.80 | 4.53 dB | +6.46 dB |
| 0.85 | 5.82 dB | +7.19 dB |
| 0.90 | 7.86 dB | +8.17 dB |
| 1.00 (old) | 54.52 dB | +14.55 dB |

Loudness normalisation was already correct and is unchanged: -23.27 LUFS mean
across the 222 outputs, 0.74 dB spread, peaks below -0.7 dBFS.

## Why there is no adult data

Every recording in the project was profiled on fundamental frequency and LPC
formant dispersion. F0 alone does not settle the question, because child and
adult female voices overlap in the 230-270 Hz band. Formant dispersion does:
a shorter vocal tract spreads the formants further apart, so a higher figure
means a smaller speaker.

| Source | F0 | F3 | Formant dispersion |
| --- | --- | --- | --- |
| Corpus reference, known child (40 files) | 269 Hz | 2965 Hz | 1149 Hz |
| clean_9m.WAV, SPEAKER_00 (104 seg) | 245 Hz | 3120 Hz | 1071 Hz |
| clean_9m.WAV, SPEAKER_01 (22 seg) | 272 Hz | 3364 Hz | 1206 Hz |
| test_audios (13 files) | 245 Hz | 3167 Hz | 1138 Hz |
| FINAL.wav, SPEAKER_00 (5 seg) | 248 Hz | 2753 Hz | 805 Hz |
| FINAL.wav, SPEAKER_01 (7 seg) | 231 Hz | 2196 Hz | 882 Hz |

Both speakers in `clean_9m.WAV` are children, and so are the `test_audios`
stimuli. The only adult-looking material is the twelve `FINAL.wav` segments,
about 12 seconds in total, which is far too little to train a class against
222 child clips.

`After Encoding/dataset/adult/README.md` lists what needs to be recorded.
[ToDo.md](ToDo.md) lists the four routes out.

## Known issue in training

`interpreting.py` splits randomly unless a `speakers.csv` file sits next to it
with `file,speaker` rows. Without it, clips of the same child can land in both
the training and test halves and the reported accuracy measures voice
recognition rather than age classification. The script prints a warning when
that happens. Until the file exists, treat any score as an upper bound.

## Environment

Python 3.14 with torch 2.12, torchaudio 2.11, transformers 5.8,
pyannote-audio 4.0.4, librosa 0.11, noisereduce 3.0.3, pyloudnorm 0.2,
soundfile 0.13, scikit-learn 1.8.

Cached models, all usable offline: `pyannote/speaker-diarization-3.1`,
`pyannote/segmentation-3.0`, `pyannote/wespeaker-voxceleb-resnet34-LM`,
`microsoft/wavlm-base-plus`, and Silero VAD via `torch.hub`.

The project is not under version control. See Mistakes.md item 17.
