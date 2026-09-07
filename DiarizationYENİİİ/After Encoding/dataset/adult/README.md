# Adult class - missing

This folder has to hold adult speech recordings before
`interpreting.py` can train anything. Nothing in this project
supplies them.

## What was checked

Every recording in the project was profiled on fundamental frequency
and on LPC formant dispersion, which tracks vocal tract length and
separates children from adults far more reliably than F0 alone.
Larger dispersion means a shorter tract, so a younger speaker.

| Source | F0 | F3 | Formant dispersion |
| --- | --- | --- | --- |
| Corpus reference, known child (40 files) | 269 Hz | 2965 Hz | 1149 Hz |
| clean_9m.WAV, SPEAKER_00 (104 seg) | 245 Hz | 3120 Hz | 1071 Hz |
| clean_9m.WAV, SPEAKER_01 (22 seg) | 272 Hz | 3364 Hz | 1206 Hz |
| test_audios (13 files) | 245 Hz | 3167 Hz | 1138 Hz |
| FINAL.wav, SPEAKER_00 (5 seg) | 248 Hz | 2753 Hz | 805 Hz |
| FINAL.wav, SPEAKER_01 (7 seg) | 231 Hz | 2196 Hz | 882 Hz |

Both speakers in clean_9m.WAV, and the test_audios stimuli, sit in
the child range. The only adult-looking material is the twelve
FINAL.wav segments, roughly 12 seconds in total. That is far too
little to train a class against 222 child clips.

## What is needed

- At least 60 clips, ideally matching the child class at around 222.
- Several different adult speakers, not one person repeated. A single
  speaker teaches the model that voice rather than adulthood.
- Both male and female speakers.
- The same recording conditions as the child corpus where possible.
- Clip lengths near the child mean of 4.2 seconds.

Drop the files in here as .wav, then run `build_dataset.py` again
followed by `interpreting.py`.

Sourcing note: the examiner's turns in a recorded assessment session
are the natural match, since they share the room and the microphone
with the child. Run `diarization.py` over such a session and keep the
examiner's cluster.
