# Child Speech

AI-assisted detection of stuttering in children. The end goal is a system
that listens to a recorded assessment session and tells a clinician where the
disfluencies are and how severe they look, so that scoring a session does not
mean listening through it by hand.

The work is being done for a thesis. The intended contribution is a proposed
method — comparing established approaches, then combining or extending them
into something new — rather than a survey or a reimplementation. That decides
the shape of everything below: baselines are mandatory, a single run is not a
result, and every design choice needs a reason that survives being written
down.

Most of what exists is groundwork rather than the detector: an audio
preprocessing chain that turns raw child speech recordings into a clean
training corpus, and a speaker diarization step feeding a child/adult
classifier, which is what separates the child's turns from the examiner's
before anything is measured.

The first work on the detector itself was done on 11-12 September 2026 and
lives in `src/`: a synthetic disfluency generator, and a baseline trained on
SEP-28k. Both are on adult English speech, because no stutter-labelled child
speech has been obtained yet and none of it is Turkish.

Started before May 2025, last worked on 19 June 2025, picked back up
7 September 2026.

**Companion notes:** [Structure.md](Structure.md) is where everything is and
how to run it. [Algorithms.md](Algorithms.md) is what the reviewed methods are
worth for this task and which ones the thesis should build on.
[ToDo.md](ToDo.md) is what is left. [Mistakes.md](Mistakes.md) is every
problem found and how it was resolved.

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

Neither of those is the target task. Stuttering detection needs speech from
children who stutter, labelled at the disfluency level — repetitions,
prolongations, blocks. This corpus has none: it is typically-developing
children narrating a story, and the filenames are clean transcripts with no
disfluency marked. It is the right material for building and testing the
pipeline, and the wrong material for training the detector. See
[ToDo.md](ToDo.md) for the corpora that would supply it.

It may still earn a role. Fluent, speaker-labelled child speech with a
measured preprocessing chain is exactly the substrate for injecting synthetic
disfluencies into, which is one of the two candidate directions in ToDo.md
Phase 3.

## Status

| Piece | State |
| --- | --- |
| Preprocessing chain | Working. 222 clips, 15.7 min, mean 4.23 s |
| Project size | 273 MB, down from 2.2 GB |
| Diarization | Working, and runs offline from the local model cache |
| Child training class | 222 clips, speaker labels in `speakers.csv` |
| Adult training class | **Missing. Nothing in this project supplies it** |
| Child/adult classifier | Not trained. Blocked on the adult class |
| Stutter-labelled audio | SEP-28k, 20896 clips of the 28177 labelled. Adults |
| Synthetic disfluencies | Generator written. Not validated by listeners |
| Stuttering detector | First baseline on SEP-28k: test macro F1 0.463 |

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

**Stuttering.** `src/` is the first work on the target task itself, and it
runs on adult English speech because that is where labels exist.
`disfluency_generator.py` injects repetitions, prolongations and blocks into
fluent speech as signal operations. `download_sep28k.py`,
`extract_wavlm_features.py` and `train_baseline.py` fetch SEP-28k, pool frozen
WavLM layers per clip and fit one logistic regression per event type. The
baseline finds interjections (F1 0.72) and word repetitions (0.59) and misses
blocks (0.28), which is expected: a block is mostly silence, and fluent speech
pauses too. Structure.md describes the line, including what the dead podcast
URLs cost.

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
- Nobody has listened to the new corpus. It is in ToDo.md.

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

## How the train/test split is kept honest

`interpreting.py` splits randomly unless a `speakers.csv` file sits next to it
with `file,speaker` rows. Without it, clips of the same child land in both
halves and the reported accuracy measures voice recognition rather than age
classification.

That file exists for the child class. The corpus filenames are transcripts and
carry no speaker identity, and no recording session notes were ever written,
so the identities were recovered from the audio: each clip was located inside
the eleven-speaker source recordings by cross-correlation and took the speaker
of whichever recording contained it. 221 of 222 matched at a correlation peak
of 0.96 or above. Per-clip evidence is in `speakers_evidence.csv`, and
Mistakes.md item 15 has the detail.

Two caveats remain. `GroupShuffleSplit` at `test_size=0.2` leaves only two or
three of the eleven speakers in the test half, so the score swings on which
ones; `GroupKFold` or `LeaveOneGroupOut` would be steadier. And the file covers
the child class only — adult clips need rows of their own once they exist, or
each becomes its own group and the leak returns on that side.

## What the literature review says

Three workbooks in `Excel Tabloları/` hold the review that was done before any
code: 79 algorithm records pulled from the papers, consolidated into 33 by
algorithm, plus 9 candidate datasets and 6 papers read in detail. Citations
are `[n]` with the name of whoever read the paper.

**On accuracy.** Sequence models lead on the fluency tasks: RNN/LSTM reaches
90-97%, BiLSTM 94.1%. CNNs on spectrograms sit around 90% in controlled
settings but drop to 77-79% when asked to separate four defect classes
(stuttering 78.95%, dyslexia 77.25%, dysphonia 76.4%). Classical ML on
engineered features reaches 85-95% on binary tasks, and LDA with SMOTE hit 93%
on landmark features. wav2vec 2.0 fine-tuning gets 76.9%, lower than the
headline numbers but from roughly 30 minutes of labelled child speech, and it
showed the least variance across folds. Text-side, BERT embeddings with
gradient boosting reached ~96% on narrative tasks.

Two numbers matter more than the leaderboard. Off-the-shelf ASR runs at a
9.3-53.3% word error rate on children's speech, and Whisper's error rate rises
to ~23% for children with moderate autism. Anything that routes through a
transcript inherits that. And speech enhancement is not cosmetic: MFFR-Net
improved STOI by 17.3%, lightweight SRU improved PESQ by 0.69, both measured
as gains to downstream accuracy.

**On the field.** The review paper on stuttering identification names the
recurring problems as small datasets, no standardisation, and poor
generalisation, and points at self-supervised models as the way out. That is
consistent with the wav2vec result above: lower peak accuracy, far less label
hunger, steadier across folds.

**On labels.** Clinical annotation covers primary types (repetitions,
prolongations, blocks), secondary behaviours (facial grimaces, head and body
movement) and tension severity 0-3. Video helps human raters on prolongations
and multisyllable repetitions, which is worth knowing before assuming
audio-only labels can be reproduced from audio-only models.

[Algorithms.md](Algorithms.md) turns this into a ranking: which methods to
build on, which to keep as baselines, and which to leave out of the detection
path entirely.

## Environment

Python 3.14 with torch 2.12, torchaudio 2.11, transformers 5.8,
pyannote-audio 4.0.4, librosa 0.11, noisereduce 3.0.3, pyloudnorm 0.2,
soundfile 0.13, scikit-learn 1.8.

Cached models, all usable offline: `pyannote/speaker-diarization-3.1`,
`pyannote/segmentation-3.0`, `pyannote/wespeaker-voxceleb-resnet34-LM`,
`microsoft/wavlm-base-plus`, and Silero VAD via `torch.hub`.

The project is a git repository at `~/Documents/GitHub/Child-Speech`. The
audio stays out of it; see [Structure.md](Structure.md) for where it lives.
