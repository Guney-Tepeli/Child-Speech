# Mistakes

Every problem found while picking this project back up on 7 September 2026,
and while building the stuttering line on 11-12 September, with what each cost
and how it was resolved. Kept as a record so the same things are not repeated
on the next pass.

Twenty-one entries: nineteen fixed, two still open.

---

## Fixed

### 1. The preprocessing chain ran in the wrong order

**What happened.** `3in1.py` ran voice activity detection first, zeroing every
non-speech sample, then handed the result to `noisereduce`.

**Why it was wrong.** `noisereduce` estimates its stationary noise profile
from the signal it is given. An input that is roughly half exact digital
silence produces a profile that describes nothing real, and the filter then
cuts into the speech instead of the noise.

**What it cost.** Root-mean-square log-spectral distance between the processed
speech and the raw speech was 23.55 dB, measured over ten random files.

**Fix.** The chain was rewritten to run noise reduction first, then the VAD,
then loudness normalisation. Distance dropped to 5.49 dB on the same files.
The rewrite now carries the name `3in1.py`; the version described here was
deleted on 7 September 2026, once these measurements were on record.

---

### 2. `prop_decrease` was left at the library default

**What happened.** `noisereduce.reduce_noise` was called without
`prop_decrease`, so it used 1.0 and tried to remove the noise completely.

**Why it was wrong.** At full strength the filter buys signal-to-noise ratio
by destroying the speech underneath. The damage does not show up by ear after
loudness normalisation puts the level back, which is why it survived.

**What it cost.** 54.52 dB of spectral distortion, an order of magnitude worse
than any other setting tested.

**Fix.** Swept 0.70 to 0.90 over twelve files and settled on 0.75, where the
SNR gain curve flattens but distortion has not yet climbed: 3.63 dB distortion
for a 6.67 dB SNR gain.

| prop_decrease | Distortion | SNR gain |
| --- | --- | --- |
| 0.70 | 2.98 dB | +3.90 dB |
| **0.75** | **3.63 dB** | **+6.67 dB** |
| 0.80 | 4.53 dB | +6.46 dB |
| 0.85 | 5.82 dB | +7.19 dB |
| 0.90 | 7.86 dB | +8.17 dB |
| 1.00 | 54.52 dB | +14.55 dB |

---

### 3. Two Hugging Face tokens were written into the source

**What happened.** `diarization.py` carried one token in a comment on line 1
and a second in the `Pipeline.from_pretrained` call.

**Why it was wrong.** A token in a file is a credential anyone with the file
can use. Copying the project, sharing a folder, or pushing to a remote leaks
it, and nothing in the code makes that visible.

**Fix.** The script now reads `HF_TOKEN` from the environment and stops with
an explanatory message when it is unset. The exposed credentials were then
revoked on 7 September 2026: one token was found in the account and revoked,
and the second did not appear there, so it had already expired or been
deleted.

---

### 4. Absolute `Desktop/` paths in every script

**What happened.** All six scripts hardcoded paths like
`/Users/guneytepeli/Desktop/Final Diarization/child`. The project had since
moved to `~/Documents`, so nothing ran.

**Fix.** Each script builds its paths from `Path(__file__).resolve()`. The
project folder can now be moved or renamed without touching the source.

---

### 5. A 1.9 GB Windows virtual environment lived inside the project

**What happened.** `diarization/.venv` was a virtualenv created on a Windows
machine, under a different user account, for Python 3.11.

**Why it was wrong.** It cannot run on macOS, it was 90 percent of the
project's total size, and its presence suggested a working environment that
did not exist.

**Fix.** Moved to the trash. The project went from 2.2 GB to 360 MB. The
packages it was meant to provide are all installed system-wide.

---

### 6. Audio went through noise reduction as int16

**What happened.** `backgroundCleaning.py` and the noise stage of `3in1.py`
read with `scipy.io.wavfile`, which returns int16, passed that straight to
`noisereduce`, and wrote it back the same way.

**Why it was wrong.** The library expects floating point. Working in integers
also means every intermediate write quantises, and the resampling from 44.1 to
16 kHz was happening in a separate step rather than on load.

**Fix.** The rewritten chain loads through librosa at 16 kHz as float32 and stays
in float until the single PCM_16 write at the end of each stage.

---

### 7. Training and inference audio were preprocessed differently

**What happened.** The corpus went through the full VAD, noise reduction and
loudness chain. The diarized test segments in `test/segments/` were raw
`torchaudio` slices.

**Why it was wrong.** A classifier trained on processed audio and tested on
unprocessed audio is partly measuring the difference between the two
pipelines. The mistake had not bitten yet only because the model was never
trained.

**Fix.** `build_dataset.py` writes `test/segments_prepped/` through the same
noise reduction and loudness settings, and `test_model.py` prefers that folder
when it exists.

---

### 8. The model output path and the model input path disagreed

**What happened.** `interpreting.py` saved to
`After Encoding/child_adult_classifier.pkl`. `test_model.py` loaded from
`DiarizationYENİİİ/child_adult_classifier.pkl`, one directory up.

**Why it was wrong.** Training would have succeeded and testing would have
failed with a file-not-found error pointing at a path that never existed.

**Fix.** Both derive the path from `Path(__file__)` and now agree. A missing
model produces a message naming the command that creates it.

---

### 9. Scripts failed late and unclearly on missing data

**What happened.** `interpreting.py` loaded WavLM, walked an empty dataset
folder, and only then raised `ValueError("Hiç ses dosyası bulunamadı.")`.

**Why it was wrong.** Roughly a minute of model loading before a failure that
was knowable from a directory listing, and the message did not say what to do
about it.

**Fix.** File collection and a class-count check now run before the model
loads. The script names the short class, the minimum it needs, and the two
commands that fix it.

---

### 10. An output folder name ended in a space

**What happened.** `loudnessNormalization.py` wrote to
`.../Final Diarization/child3 ` with a trailing space.

**Why it was wrong.** It creates a folder that looks identical to `child3` in
most listings and breaks any path typed by hand.

**Fix.** Renamed to `child3_final`, matching what `3in1.py` already used.

---

### 11. Embeddings were recomputed on every run

**What happened.** `interpreting.py` ran WavLM over the whole dataset each
time, even when only a classifier hyperparameter had changed.

**Fix.** Embeddings are cached in `embeddings_cache.npz`, keyed on file path,
modification time and size, so edited files are recomputed and untouched ones
are not.

---

### 12. `LogisticRegression` was fitted without class weights

**What happened.** The classifier used default settings while the intended
dataset was 222 child clips against however many adult clips could be found.

**Why it was wrong.** On an imbalanced set the model can score well by
predicting the majority class, and accuracy hides it.

**Fix.** `class_weight="balanced"`.

---

### 13. Unused imports and a mislabelled plot

**What happened.** `loudnessNormalization.py` imported `Pedalboard`, `Gain`
and `Limiter` but never used them, and `plot_waveforms.py` titled its second
panel "Pedalboard ile Islenmis Ses" when the processing is a `np.tanh` soft
clip.

**Why it mattered.** The import implies a dependency the code does not have,
and the title describes a signal path that was never taken. Both would have
misled anyone reading the code to work out what was done.

**Fix.** Import removed, title corrected, and the plot now points at the
current chain's output.

---

### 14. Two chains sat side by side in the same folder

**What happened.** After the chain was rewritten, the folder held both the old
`3in1.py` and the new `pipeline_v2.py`, plus three standalone stage scripts
that still named the old chain's deleted output folders.

**Why it was wrong.** Nothing in the folder listing said which chain was
current. Running the old one produced a corpus that looked finished and was
damaged, with no warning.

**Fix.** The old `3in1.py` was deleted and the rewritten chain took its name,
so there is one chain in the folder and one obvious file to run. Its behaviour
and its measurements are recorded in items 1 and 2 above, which is the reason
the file itself was not worth keeping.

The three stage scripts import that chain rather than holding their own copies
of the settings, so a single stage can be redone without drifting from a full
run. Because `3in1` starts with a digit it cannot be written as an `import`
statement; they use `importlib.import_module("3in1")`.

Verified by hashing all 222 outputs, then running the three stage scripts in
sequence, then running the full chain: identical both times.

---

### 15. The train/test split leaked speakers

**What happened.** `train_test_split(..., stratify=y)` splits at random. The
222 corpus clips come from eleven children, so clips of the same child landed
in both halves.

**Why it was wrong.** The test score then partly measured whether the model
recognised a voice it had already heard, not whether it could tell a child
from an adult. It reads high and does not reproduce on a new speaker.

**Fix.** `interpreting.py` switches to `GroupShuffleSplit` when a
`speakers.csv` with `file,speaker` rows sits beside it. That file now exists.

The mapping was assumed to need the recording session notes, because the
corpus filenames are transcripts and carry no speaker identity. No such notes
exist. The identities were recovered from the audio instead: the clips were
cut from
`~/Desktop/Child Speech/english_children-2/english_free_speech/files_in_one_part`,
which holds one folder per speaker, and the folder name is the identity
(`01_M_native` through `11_M_native`). Each clip was located inside those
recordings by normalised cross-correlation, and took the speaker of whichever
recording contained it.

Verified on all 222 clips: 221 matched at a correlation peak of 0.96 or above,
median 0.997, with a median margin of 0.68 to the second-best speaker. One
clip, `the girl wakes up in the morning.wav`, peaked at only 0.584 against
0.480 for the runner-up; it was assigned `08_F_nonNative`, which came top on
two different window lengths, but that one row is a judgement call rather than
a match. Per-clip scores, margins and offsets are in `speakers_evidence.csv`
next to `speakers.csv`.

Clips per speaker: 43, 32, 32, 26, 18, 18, 17, 11, 9, 8, 8.

Two things still constrain the score. `GroupShuffleSplit` at `test_size=0.2`
puts two or three of the eleven speakers in the test half, so the number
depends heavily on which ones; `GroupKFold` or `LeaveOneGroupOut` would give a
more stable figure. And `speakers.csv` covers the child class only — once
adult recordings arrive they need rows too, otherwise each adult clip becomes
its own group and the leak returns on that side.

---

### 17. The project was not under version control

**What happened.** There was no git repository, so no history of what changed,
no way to compare against a previous state, and no protection against
overwriting work.

**Why it mattered.** Two of the mistakes above (the wrong stage order and the
default `prop_decrease`) were only findable by re-measuring, because there was
no record of what had been tried.

**Fix.** The project is a git repository at
`~/Documents/GitHub/Child-Speech`. The audio stays out of it: `.gitignore`
excludes every audio extension, because the corpus is voice recordings of
children and is personal data. The scripts and these notes are tracked.

A full copy taken before the repository existed, audio included, is kept at
`~/Desktop/Child-Speech-yedek-2026-09-07`.

---

### 18. The notes did not say what the project was for

**What happened.** README.md opened by describing a preprocessing chain and a
child/adult classifier. Neither is the point. The project is AI-assisted
detection of stuttering in children; both of those are groundwork for it.

**Why it mattered.** Anyone picking the repository up, including its own
author after two months away, would optimise the pipeline and never notice
that the corpus cannot train the target task. It has no disfluency labels and
the children in it are typically developing. The ToDo list read as though the
adult class were the last blocker, when it only unblocks diarization.

**Fix.** README.md now states the goal first and says plainly what the corpus
can and cannot be used for. The literature review in `Excel Tabloları/` is
summarised there, and getting stutter-labelled audio is ToDo.md item 1.

---

### 20. The official SEP-28k-E split left three speakers in train

**What happened.** SEP-28k-E ships a speaker-exclusive train/dev/test split,
which is the right property and the reason to use it. Its design puts the
podcast hosts in train and the guests in dev and test. Three of the eight
podcasts could not be downloaded, and the hosts went with them; one person
hosts two of the remaining shows. Train ended up with three speakers against
136 in dev and 143 in test.

**Why it was wrong.** A classifier fitted on three voices can reach a good
training score by recognising those three voices. Nothing in the metric would
show it, because the test speakers are different people, so the failure would
appear as an unexplained low test score rather than as a diagnosis.

**Fix.** `src/train_baseline.py` keeps the official test set untouched, so the
numbers still sit next to published SEP-28k-E results, and splits the official
dev speakers in half: one half stays dev, the other joins train. Train is now
71 speakers, dev 68, test 142, and no speaker appears in two splits. What is
given up is the host/guest separation of the official split, which is worth
saying in the thesis: a guest in test can share an episode, and therefore a
room and a microphone, with a host in train.

---

### 21. A background command reported success while the script had failed

**What happened.** Feature extraction was run as
`python ... > log 2>&1; tail -3 log`. The shell reported the exit status of
`tail`, so a crashed Python run came back as exit code 0 and was announced as
finished.

**Why it was wrong.** The run had stopped at clip 2336 of 20896 on a clip
shorter than three seconds. The claim that it had completed was wrong and was
only caught by reading the log.

**Fix.** The command now captures the Python exit status before the `tail` and
exits with it. Nine SEP-28k clips are labelled shorter than three seconds
(2.54-2.9 s) and are processed one at a time at their true length rather than
padded to three seconds, since padding would insert exactly the silence a
block is made of.

---

## Still open

### 19. A third of SEP-28k could not be downloaded

**What happens.** SEP-28k ships podcast URLs rather than audio. 127 of the 385
episodes no longer resolve: 85 on feedproxy.google.com and 5 on
istuttersowhat.com return 404, 35 on feeds.soundcloud.com drop the connection,
and 2 on traffic.libsyn.com fail intermittently. That leaves 20896 of the
28177 labelled clips, 19519 of them once the clips annotated as poor audio,
music, no speech or difficult to understand are removed.

**Why it matters.** Three whole podcasts are gone — StutteringIsCool,
StrongVoices and IStutterSoWhat — so this is not a random 74% sample of
SEP-28k. Published SEP-28k numbers were measured on the full set and are
therefore not directly comparable with anything measured here. It also caused
item 20.

**How to fix.** There is no fix that restores the original audio. The honest
options are to state the loss and the episode list wherever a number is
reported, and to check whether a mirror is usable: Kaggle carries a copy of
the clips (`ikrbasak/sep-28k`), uploaded by a third party, whose provenance
and redistribution rights were not verified. `corpora/sep28k/failed_episodes.csv`
lists every lost episode with its URL and error.

---

### 16. Nobody has listened to the output

**What happens.** Every check on the new corpus has been a measurement.
Distortion is down from 23.55 dB to 5.49 dB and loudness sits at -23.27 LUFS
with 0.74 dB spread, but no one has heard a single file.

**Why it matters.** Measurements catch what they are designed to catch.
Musical noise, clipped word onsets and VAD cutting off quiet sentence endings
are all audible before they are measurable.

**How to fix.** Spot-check ten clips from `child_v2_final/` against the same
ten in `child/`, listening for onsets and endings in particular, before the
corpus is used for anything. ToDo.md item 2 names ten chosen to cover the
three failure modes: heavy VAD silencing, high spectral distortion, and clips
short enough that a trimmed onset takes a whole word.

---
