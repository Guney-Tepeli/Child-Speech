# ToDo

Written 7 September 2026, after the pick-up session. Everything below is what
is left. The finished work is described in [README.md](README.md); every
problem found and how it was resolved is in [Mistakes.md](Mistakes.md).

## Blocking

### 1. Get adult speech recordings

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

Once the folder has audio:

```bash
cd "DiarizationYENİİİ/After Encoding"
python3 build_dataset.py && python3 interpreting.py && python3 test/test_model.py
```

## Should do before trusting any score

### 2. Write speakers.csv

Mistakes.md item 15.

`interpreting.py` splits randomly unless a `speakers.csv` sits next to it with
`file,speaker` rows. Without it, clips of the same child land in both the
training and test halves, and the reported accuracy measures voice recognition
rather than age classification. The script prints a warning when this happens,
but the warning does not fix the number.

The 222 corpus filenames are transcripts, so they carry no speaker identity.
The mapping has to come from the recording session notes.

### 3. Listen to a sample of child_v2_final

Mistakes.md item 16.

Every check so far has been a measurement. Distortion is down from 23.55 dB to
5.49 dB and loudness is on target, but nobody has actually listened to the new
output. Spot-check ten clips before the corpus is used for anything.

## Worth doing, not urgent

### 4. Put the project under version control

Mistakes.md item 17 has the commands. Without it there is no record of what
was tried, which is how the two audio bugs stayed hidden for months.

### 5. Consider a stronger classifier head

`interpreting.py` mean-pools WavLM across time and fits logistic regression.
That throws away the temporal structure. If accuracy is short once real adult
data arrives, attention pooling or a small MLP head is the next thing to try.

---

## Done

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
