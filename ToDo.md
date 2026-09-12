# ToDo

Written 7 September 2026, after the pick-up session, and reorganised the same
day around what the thesis needs. Everything below is what is left. The
finished work is described in [README.md](README.md); where everything lives
is in [Structure.md](Structure.md); which methods are worth building on is in
[Algorithms.md](Algorithms.md); every problem found and how it was resolved is
in [Mistakes.md](Mistakes.md).

The output is a thesis whose contribution is a proposed method: compare the
established approaches, then combine or extend them into something new. The
phases below are ordered by what blocks what, not by how interesting they are.
Phase 1 blocks everything.

## Phase 1 — data and ground rules

### 1. Get stutter-labelled child speech

Nothing in this project can train the detector the project is for. The 222
clips are typically-developing children narrating a story, and the filenames
are clean transcripts with no disfluency marked. Fixing the adult class, the
split and the noise reduction all improve the pipeline; none of them produces
a stuttering label.

`Excel Tabloları/Dataset - Algorithms.xlsx` lists four stutter-labelled
corpora. SEP-28k was downloaded on 11 September 2026; the other three still
need an access request:

| Corpus | What is in it | Access |
| --- | --- | --- |
| SEP-28k | The field's benchmark for stuttering event detection, largely adult | https://github.com/apple/ml-stuttering-events-dataset |
| TalkBank Voices-CWS | 11 female, 11 male, reading task | https://sla.talkbank.org/TBB/fluency/Voices-CWS/reading/10ma.cha |
| UCLASS | Counts not recorded | https://xip.uclb.com/product/uclass |
| FluencyBank - Hakim | 14 boys, 2 girls | https://talkbank.org/fluency/access/Hakim.html |

SEP-28k is what makes the results comparable to published work, and comparable
numbers are what a method proposal is judged on. The child corpora are what
make the claim about children rather than about adults. The thesis probably
needs both: pre-train or benchmark on SEP-28k, evaluate on child data.

What SEP-28k actually yielded: 20896 of the 28177 labelled clips, because 127
of the 385 episodes are no longer downloadable. Three whole podcasts are gone
with them. The clips are under `corpora/sep28k/clips/`, out of git, and the
loss is Mistakes.md item 19. The three child corpora are the ones that still
need applying for, and the applications take long enough that they should be
sent before any more model work.

The Turkish search behind item 7 was run on 11 September 2026 and found no
downloadable Turkish child speech corpus. The two closest candidates are now
rows in the workbook: PhonBank's Turkish Istanbul corpus (2-8 years,
phonological development, audio presence unverified) and the TÜ_DE-cL2 corpus
in Hamburg (eight Turkish-German bilingual children, 3-6.5 years, video,
access by request). Turkish stuttering data: none found, open or otherwise.

Fill the empty `Label granularity`, `Hours` and `Access terms` columns in the
workbook while doing this. Those three facts decide which corpus is usable and
none of them is recorded.

If item 7 is pursued, healthy Turkish child speech is a separate search with
no candidate yet. `~/Desktop/Child Speech/sps-corpus-3.0-2026-03-09-tr` looks
like one and is not: Common Voice spontaneous speech, 46 clips, 0.27 hours, 10
speakers, mostly in their sixties, no children.

### 2. Decide the label scheme and the metric, and write them down

Before any model runs, because both are unchangeable afterwards without
invalidating every number already produced.

- **Label scheme.** Clinical annotation distinguishes primary types
  (repetition, prolongation, block), secondary behaviours, and a 0-3 tension
  score. Whatever is chosen is the ceiling on what the model can ever output.
- **Granularity.** Event detection and clip-level severity are different
  problems with different metrics. Pick one as the thesis's task.
- **Metric.** Event-level F1 and per-class recall, matching how the field
  reports, so the results sit next to published ones. Clip accuracy is not a
  fluency metric.
- **Split protocol.** Speaker-disjoint, fixed, written to a file the way
  `speakers.csv` already is for the local corpus. With few speakers, use
  `LeaveOneGroupOut` or repeated `GroupKFold` rather than one 80/20 draw, and
  report mean and spread. A single run is not a result.

### 3. Ethics, consent and licence

Clinical recordings of children. A thesis will be asked for an ethics
statement, and every public corpus above has terms that decide whether it can
be used, redistributed, or have derived features published.

Nothing in this repository currently records any of this: not the ethics
approval covering the 222 local clips, not the consent under which they were
made, not the licence of each downloaded corpus. Write it down before the
audio lands on a laptop, not while writing the thesis.

## Phase 2 — baselines

### 4. Build two baselines on the chosen split

A proposed method is only a contribution if it beats a competent alternative
under identical conditions. Two floors, per [Algorithms.md](Algorithms.md):

- **Simple and interpretable.** MFCC with classical ML — SVM, LDA or XGBoost.
  Trains in minutes, easy to debug, and the table reports 85-95% on binary
  tasks with LDA at 93% on landmark features.
- **Respectable and published.** A self-supervised encoder with a sequence
  head, which is the current standard approach. WavLM is already cached and
  already loaded by `interpreting.py`.

Both on the same data, the same split and the same metric as everything that
comes after.

The second floor now exists for stuttering, on SEP-28k rather than on the
child corpus: `src/train_baseline.py` fits one logistic regression per event
type on frozen WavLM features and reports per-class F1. Test macro F1 is
0.463, best on layer 10, with blocks at 0.28 and interjections at 0.72; the
run is in `reports/baseline_wavlm_sep28k.json` and the design is described in
Structure.md. What is still missing here is the first floor, the MFCC and
classical ML baseline, on the same split.

The split needed one change, recorded as Mistakes.md item 20: SEP-28k-E puts
only podcast hosts in train, and after the dead episodes that left three
speakers.

### 5. Frame-level output instead of mean pooling

`interpreting.py` mean-pools WavLM across time. That is defensible for child
versus adult, which is a property of a whole clip, and indefensible for a
disfluency, which is an event at a point in time. This has to change before
any stuttering model is trained, and it is the same change that ToDo item 9
describes for the child/adult head.

## Phase 3 — the proposed method

### 6. Combine the interpretable and the label-efficient lines

The gap the review exposes, written up in [Algorithms.md](Algorithms.md): the
interpretable work (acoustic landmarks, syllabic clusters, LPC formants) and
the label-efficient work (self-supervised encoders) have not been combined.
Both are already partly implemented here — `acoustic_age.py` computes LPC
formants, `interpreting.py` runs WavLM.

A model that consumes both and can point at which evidence fired is a
defensible contribution. Another wav2vec-plus-BiLSTM is not.

This item stays deliberately open until Phase 1 and 2 are done, because what
is worth proposing depends on where the baselines actually fail.

Item 7 is a second candidate direction. The two are not exclusive: an
interpretable hybrid trained partly on synthetic disfluencies is one proposal,
not two.

### 7. Candidate direction: synthetic disfluency and cross-lingual transfer

Suggested from outside the project on 7 September 2026, in its original form
as: train on open English child speech-disorder corpora, transfer to Turkish,
and cover the missing Turkish clinical data by simulating known Turkish
phonological error patterns on healthy Turkish child speech.

The skeleton is sound — learn on a large English corpus, move to a smaller
target language, synthesise what is missing — and it is a standard approach in
low-resource clinical speech. Two things have to change before it fits.

**It has to be about stuttering, not phonological errors.** Sound deletion,
substitution and distortion are speech sound disorder, an articulation
problem. This thesis is about fluency. Different disorder, different labels,
different metric, different corpora.

Retargeting it to stuttering makes the idea stronger, not weaker:

- **The synthesis is physically faithful.** Stuttering is a timing event at
  the acoustic level. A repetition is a syllable segment cut and re-spliced
  two to four times with short pauses; a prolongation is a time-stretch of a
  steady-state sound with pitch held; a block is silence plus a tense onset.
  These are signal operations and the result genuinely sounds like the thing.
  A phonological substitution is not: turning /k/ into /t/ means producing a
  new phoneme in the child's own voice, coarticulation and all, and a spliced
  version teaches the model the splice rather than the error.
- **Stuttering travels across languages.** A repetition is a repetition in
  Turkish and in English. Phonological error inventories are language-specific
  and the common Turkish errors are not the common English ones, so English to
  Turkish transfer is far better founded for fluency than for articulation.
- **There is precedent in this project's own review.** The Kaldi ASR paper in
  `Important Articles.xlsx` taught its model stuttering by generating
  artificial repetitions. Synthetic disfluency injection is an existing
  technique, not a claim made from nothing.
- **It gives the local corpus a role.** The 222 clips are fluent, speaker-
  labelled child speech with a measured preprocessing chain. That is exactly
  the substrate to inject synthetic disfluencies into, which settles the open
  question of what the corpus is for.

**The claim that no clinical data is needed is wrong.** Synthetic data can
train a model. It cannot evaluate one. A model trained on rules the author
wrote, and tested on data generated by the same rules, measures the simulator
rather than the method, and the circularity is the first thing a reader will
attack. Real Turkish disordered child speech is still required, but only as a
test set — tens of children rather than hundreds. The requirement drops
sharply; it does not disappear.

**The weakest link is Turkish child audio.** There is none in hand.
`~/Desktop/Child Speech/sps-corpus-3.0-2026-03-09-tr` is Common Voice
spontaneous speech: 46 clips, 0.27 hours, 10 speakers, 21 of them in their
sixties and 3 teenagers, no children. Healthy Turkish child speech has to be
found before the synthesis step has anything to run on.

#### Roadmap

1. **Write the simulator and validate it.** A tool that turns fluent speech
   into disfluent speech: repetition, prolongation, block, with the event
   type, repetition count, stretch ratio and block duration as parameters.
   Validate by mixing its output with real SEP-28k examples and asking
   listeners — ideally a speech therapist — to tell them apart. That single
   experiment is what makes the simulator defensible.

   The tool is written: `src/disfluency_generator.py`, three functions, each
   returning the event's position in the output timeline.
   `src/test_generator.py` runs all three over one clip. Nothing is validated
   yet. One person listening to one clip of their own voice on 8 September
   2026 said it sounded like stuttering, which says the code works and says
   nothing about whether the output is defensible. The listening experiment
   above is still the whole of this step.

2. **Close the artefact trap.** The danger is that the model learns the splice
   rather than the disfluency. The control is to apply the same cut-and-paste
   surgery in a way that stays fluent — same number of edits, no repetition
   produced — and check that the model still calls those clips fluent. If it
   does not, it is detecting editing, and every downstream number is void.
   This experiment is a section of the thesis in its own right.

3. **Run the English arm on real data.** Train and evaluate on SEP-28k, which
   is what makes the numbers comparable to published work. In the same
   experiment, measure whether adding synthetic data improves the score on the
   real test set. That is the proof that the simulator is worth anything, and
   it is measured on real audio.

4. **Draw the low-label curve.** Restrict the real labelled data to 5, 15, 30
   and 60 minutes, and at each point compare with and without synthetic
   augmentation. The resulting curve is the thesis's central figure: synthetic
   augmentation is worth so many minutes of real annotation.

5. **Add the Turkish arm.** Find healthy Turkish child speech, run the
   simulator over it, and fine-tune the English-trained model. Evaluate on
   real Turkish clinical audio if any can be obtained; if not, say so as a
   limitation and narrow the claim to what the data supports.

Steps 1-4 need no Turkish data and stand as a thesis on their own. Step 5
enlarges the contribution if the data appears and costs nothing if it does
not. Sequencing it this way is what keeps the thesis from depending on a
corpus that may never arrive.

#### If Turkish data cannot be found

- **Change the regime, not the language.** Stay in English and let the
  contribution be how much synthetic disfluency augmentation buys in a
  low-label regime. Steps 1-4 already produce that.
- **Measure domain shift instead of language shift.** Train on SEP-28k, test
  on FluencyBank and UCLASS: different recording conditions, different ages,
  real audio throughout.
- **Collect a small Turkish set.** Twenty to forty children through a school
  or clinic, for testing only. Ethics approval takes long enough to eat a
  thesis timetable, so this has to start early or not at all.

### 8. Plan the ablations while building, not afterwards

Each design choice needs a row in a table showing what happens without it. Two
axes already exist for free: the preprocessing measurements in README.md, and
the VAD question in item 9 below.

## Phase 4 — corpus quality

### 9. The VAD stage may be deleting the evidence

A block is a silence where speech was expected. The chain gates non-speech to
silence, and in the worst clip 72% of the samples were silenced. For the
child/adult task that is harmless. For stuttering it may remove exactly what
is being detected.

The stuttering path likely needs the VAD stage disabled or made
silence-preserving. This reverses the direction of item 11 below, so decide it
before spending time tuning noise reduction.

### 10. Listen to a sample of child_v2_final

Mistakes.md item 16.

Every check so far has been a measurement. Distortion is down from 23.55 dB to
5.49 dB and loudness is on target, but nobody has actually listened to the new
output.

Ten clips picked to cover the three ways the chain can damage audio. Play each
one from `child/` and then from `child_v2_final/`. `kept` is the fraction of
output samples that still carry signal, `dist` the log-spectral distance to
the raw clip in dB; corpus medians are 0.891 and 0.78.

| Clip | What to listen for | kept | dist |
| --- | --- | --- | --- |
| `and then he found a dog ` | VAD silenced 72% of the clip | 0.279 | 0.49 |
| `and then they fell to the water` | same, over 8.5 s | 0.285 | 1.14 |
| `the little boy said shhhhh ` | the fricative may not survive VAD | 0.372 | 0.44 |
| `they looked again and then they found a frog ` | worst distortion, musical noise | 0.999 | 10.72 |
| `and the little boy called him` | distortion on a short clip | 0.998 | 8.55 |
| `the owl comed out of his nest` | distortion | 0.998 | 8.53 |
| `and then he's like no ` | shortest clip, clipped word onset | 0.994 | 0.99 |
| `a dog fell out ` | short and distorted | 0.998 | 6.43 |
| `and then they saw little baby frogs ` | typical clip | 0.901 | 0.85 |
| `cause he thinks the frog might be in there ` | typical clip | 0.901 | 0.82 |

Trailing spaces in those names are real. In `child_v2_final/` each one carries
the `_noiseReduced_speech_lufs` suffix.

### 11. Noise reduction is leaving too much background noise

Heard on 7 September 2026, listening to `child_v2_final` against `child`. The
measurements say the chain is gentle — 5.49 dB spectral distance to the raw
audio, down from 23.55 dB — but gentle is not the same as clean, and the
processed clips still carry audible background noise.

The current setting is `prop_decrease=0.75` with stationary noise reduction.
It was chosen to stop the filter eating speech, not to maximise how much noise
it removes, and the sweep in README.md shows the trade: 0.90 buys +8.17 dB of
SNR at 7.86 dB of distortion, against +6.67 dB at 3.63 dB for 0.75.

Things to try, cheapest first:

- Raise `prop_decrease` and listen again. The sweep numbers alone cannot say
  where the audible break-even sits.
- `stationary=False`. The recordings are room noise plus whatever moved during
  the session; a stationary profile cannot follow that.
- Estimate the noise profile from a genuinely silent stretch of each recording
  and pass it to `noisereduce` explicitly, rather than letting it infer one
  from a clip that is mostly speech.
- A learned denoiser if none of the above is enough.

Read item 9 first. Enhancement models are trained on clean or synthetically
noisy speech and barely validated on pathological speech, so removing more
noise is not automatically an improvement for this task.

## Phase 5 — the pipeline side

### 12. Get adult speech recordings

This one serves diarization, not the detector: telling the child's turns from
the examiner's is what makes a session recording usable at all. Whether it
belongs in the thesis depends on whether the end-to-end pipeline is part of
the claim or just infrastructure.

`After Encoding/dataset/adult/` is empty and nothing in this project can fill
it. Both diarized speakers in `clean_9m.WAV` and all of `test_audios` profile
as children; the only adult-sounding material is 12 segments from `FINAL.wav`,
about 12 seconds total.

Four routes, not yet chosen:

- **Rule-based classifier instead of a trained one.** Needs no training data.
  Threshold on LPC formant dispersion: the child corpus sits near 1149 Hz, the
  FINAL.wav adults near 805-882 Hz, so a cut around 1000 Hz separates them.
  Calibrate on the 12 segments, ship it, and keep the WavLM model for later.
  Fastest route to something that runs.
- **Record adults yourself.** Best match, since the microphone and the room
  stay the same. Target 60+ clips minimum, ideally near the child count of
  222; several speakers, both sexes, clips around the child mean of 4.2 s.
- **Public corpus.** LibriSpeech or Common Voice. Different microphones and
  rooms, so the model may end up learning the recording conditions rather than
  the speaker's age.
- **Existing recordings elsewhere.** Run `acoustic_age.py` over the folder
  first to confirm the speakers really are adults.

Once the folder has audio, add a `file,speaker` row for every adult clip to
`After Encoding/speakers.csv` before training. The file currently covers the
child class only, and `interpreting.py` gives any clip missing from it a group
of its own, which puts the same adult in both halves of the split. Then:

```bash
cd "DiarizationYENİİİ/After Encoding"
python3 build_dataset.py && python3 interpreting.py && python3 test/test_model.py
```

### 13. A stronger head for the child/adult classifier

`interpreting.py` mean-pools WavLM across time and fits logistic regression.
If accuracy is short once real adult data arrives, attention pooling or a
small MLP head is the next thing to try. Same change as item 5, different
task.

---

## Done

- **Write speakers.csv.** 7 September 2026. Mistakes.md item 15. The mapping
  was expected to come from recording session notes; no notes exist. The clips
  turned out to be cuts from
  `~/Desktop/Child Speech/english_children-2/english_free_speech/files_in_one_part`,
  which stores one folder per speaker with the identity in the folder name, so
  each clip was located inside those recordings by cross-correlation and took
  that speaker. 221 of 222 matched at 0.96 or above; the one weak row is noted
  in Mistakes.md. `speakers.csv` and `speakers_evidence.csv` are checked in.

- **Put the project under version control.** 7 September 2026. Mistakes.md
  item 17. The repository is `~/Documents/GitHub/Child-Speech`; audio is
  excluded by `.gitignore` and lives in the dated Desktop backup.

- **Retire the superseded scripts.** 7 September 2026. The old `3in1.py` was
  deleted and the rewritten chain took its name, so there is only one chain in
  the folder now. `backgroundCleaning.py`, `speech_detection.py` and
  `loudnessNormalization.py` are per-stage entry points into it, importing its
  functions instead of holding their own copies. Running the three in sequence
  reproduces a full run byte for byte, verified over all 222 files.

- **Revoke the leaked Hugging Face tokens.** 7 September 2026. One token was
  found in the account and revoked. The second one written in `diarization.py`
  did not appear in the account, so it had already expired or been deleted.
  Both are out of the source either way; the script reads `HF_TOKEN` from the
  environment now.
- **Delete the v1 chain output.** 7 September 2026. `child_step1_speech/`,
  `child_step2_noise/` and `child3_final/` removed once the v1-to-v2
  comparison was written up in Mistakes.md. Freed 87 MB; the project is now
  273 MB. The raw `child/` corpus and the full v2 chain are untouched.
