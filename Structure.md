# Structure

Where everything is. Start here if you are new to the repository; the other
three notes are [README.md](README.md) for what the project does,
[ToDo.md](ToDo.md) for what is left, and [Mistakes.md](Mistakes.md) for every
problem found and how it was resolved.

## The repository holds no audio

`.gitignore` excludes every audio extension, because the corpus is voice
recordings of children and is personal data. So a fresh clone contains the
scripts and these notes and nothing else: the folders the scripts expect —
`Final Diarization/child`, `Final Diarization/child_v2_final`,
`After Encoding/dataset/child`, `DiarizationYENİİİ/voices` — are absent, and
every script that touches audio fails until they are supplied.

A full copy of the project taken 7 September 2026, audio included, is at
`~/Desktop/Child-Speech-yedek-2026-09-07`. Run anything that reads audio from
there, or point the scripts at it.

The 222 child clips were originally cut from an eleven-speaker corpus at
`~/Desktop/Child Speech/english_children-2/english_free_speech/files_in_one_part`,
which stores one folder per speaker and encodes the speaker identity in the
folder name (`01_M_native` through `11_M_native`). That is where
`speakers.csv` came from.

## Layout

```
README.md                   what the project is, why it is built this way
ToDo.md                     what is left
Mistakes.md                 problems found, and their fixes
Structure.md                this file

Final Diarization/          audio preprocessing
  3in1.py                   the chain: noise -> vad -> loudness
  backgroundCleaning.py     stage 1 alone: child -> child_v2_step1_noise
  speech_detection.py       stage 2 alone: -> child_v2_step2_speech
  loudnessNormalization.py  stage 3 alone: -> child_v2_final
  plot_waveforms.py         before/after waveform plot for one file
  child/                    (not in git) 222 raw clips, 44.1 kHz
  child_v2_step1_noise/     (not in git) chain intermediates
  child_v2_step2_speech/    (not in git)
  child_v2_final/           (not in git) chain output, 16 kHz, -23 LUFS

DiarizationYENİİİ/          speaker work
  diarization/
    diarization.py          pyannote speaker-diarization-3.1
    test_audios/            (not in git) 13 short reference clips
  voices/                   (not in git) clean_9m.WAV 9m53s, FINAL.wav 31s
  loudness_normalized_audio/  (not in git) both of the above, normalised
  After Encoding/
    build_dataset.py        fills dataset/, preps the test segments
    interpreting.py         WavLM embeddings -> logistic regression
    acoustic_age.py         F0 + formant profiler for triaging recordings
    speakers.csv            file,speaker rows for the grouped train/test split
    speakers_evidence.csv   per-clip match score, margin and source offset
    dataset/child/          (not in git) 222 processed clips
    dataset/adult/          empty except README.md, which says what is needed
    test/test_model.py      runs the trained model over the test segments
    test/segments/          (not in git) 12 diarized segments from FINAL.wav
    test/segments_prepped/  (not in git) same, preprocessed to match training
```

## Filenames

Corpus filenames are the transcripts, so `the boy is asleep .wav` contains
exactly that sentence. Trailing spaces before `.wav` are part of the names and
have to be preserved. The preprocessing chain appends its stages, so one clip
appears as `X.wav` in `child/` and `X_noiseReduced_speech_lufs.wav` in
`child_v2_final/` and `dataset/child/`. `speakers.csv` carries a row for both
forms, because `interpreting.py` looks the speaker up by bare filename.

Diarization output is named `NNN_SPEAKER_XX_start_end.wav`.

## Generated, and therefore not in git

`embeddings_cache.npz` (WavLM embeddings, keyed by path, mtime and size),
`child_adult_classifier.pkl` (the trained model), `test_results.csv`
(per-file probabilities from `test_model.py`), and `acoustic_profiles.json`
(output of `acoustic_age.py`). All are rebuilt by re-running the script that
produced them.

## Entry points

```bash
# corpus: raw child/ -> child_v2_final/
python3 "Final Diarization/3in1.py"

# dataset: fills dataset/child, preps the test segments,
#          reports the adult class as blocked
python3 "DiarizationYENİİİ/After Encoding/build_dataset.py"

# train, once dataset/adult has recordings
python3 "DiarizationYENİİİ/After Encoding/interpreting.py"

# inference over the diarized segments
python3 "DiarizationYENİİİ/After Encoding/test/test_model.py"

# profile a folder of unknown recordings for child vs adult
python3 "DiarizationYENİİİ/After Encoding/acoustic_age.py" /path/to/folder
```

Diarization is separate and needs no token, because every pyannote checkpoint
is already in the local Hugging Face cache:

```bash
HF_HUB_OFFLINE=1 python3 "DiarizationYENİİİ/diarization/diarization.py"
```

Without `HF_HUB_OFFLINE=1` the script reads a token from the `HF_TOKEN`
environment variable. Never put a token in the source.
