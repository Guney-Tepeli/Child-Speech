# ToDo

Written 7 September 2026, after the pick-up session. Everything below is what
is left. The finished work is described in [README.md](README.md); where
everything lives is in [Structure.md](Structure.md); every problem found and
how it was resolved is in [Mistakes.md](Mistakes.md).

## Blocking

### 1. Get stutter-labelled child speech

Nothing in this project can train the detector the project is for. The 222
clips are typically-developing children narrating a story, and the filenames
are clean transcripts with no disfluency marked. Fixing the adult class, the
split and the noise reduction all improve the pipeline; none of them produces
a stuttering label.

`Excel Tabloları/Dataset - Algorithms.xlsx` lists three stutter-labelled
corpora, none of them downloaded yet:

| Corpus | What is in it | Access |
| --- | --- | --- |
| TalkBank Voices-CWS | 11 female, 11 male, reading task | https://sla.talkbank.org/TBB/fluency/Voices-CWS/reading/10ma.cha |
| UCLASS | Counts not recorded | https://xip.uclb.com/product/uclass |
| FluencyBank - Hakim | 14 boys, 2 girls | https://talkbank.org/fluency/access/Hakim.html |

SEP-28k comes up repeatedly in the papers as the benchmark for stuttering
event detection and is not in the table; it belongs there.

What has to be settled before downloading anything:

- **Which label scheme.** The clinical annotation work distinguishes primary
  types (repetition, prolongation, block), secondary behaviours, and a 0-3
  tension score. Picking one decides what the model can ever output.
- **Whether the labels are per-event or per-clip.** Event detection and
  clip-level severity are different problems with different metrics.
- **Access terms.** These are clinical recordings of children. Read what each
  corpus permits before the audio lands on a laptop.
- **Whether the local corpus still has a role.** It is unlabelled for
  stuttering, but it is the same population and the same recording style, so
  it may be worth keeping for self-supervised pre-training or as a
  fluent-speech control set.

### 2. Get adult speech recordings

This one is for the diarization side, not the detector: telling the child's
turns from the examiner's is what makes a session recording usable at all.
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

## Should do before trusting any score

### 3. Listen to a sample of child_v2_final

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

### 4. Noise reduction is leaving too much background noise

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

Whatever changes, re-measure distortion and re-listen. This item exists
because a measurement said one thing and an ear said another.

## Worth doing, not urgent

### 5. Consider a stronger classifier head

`interpreting.py` mean-pools WavLM across time and fits logistic regression.
That throws away the temporal structure. If accuracy is short once real adult
data arrives, attention pooling or a small MLP head is the next thing to try.

The literature review points the same way for the detector itself, and more
strongly: mean-pooling is defensible for child versus adult, which is a
property of the whole clip, and indefensible for stuttering, which is an event
at a point in time. RNN/LSTM and BiLSTM report 90-97% on fluency tasks
precisely because they keep the sequence. See the review section in
[README.md](README.md).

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
