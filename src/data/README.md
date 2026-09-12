# Input audio for the disfluency generator

Put the recordings you want to make disfluent in this folder, then run:

    .venv/bin/python src/test_generator.py src/data/<your file>.wav

The three outputs (`output_repetition.wav`, `output_prolongation.wav`,
`output_block.wav`) are written next to the input.

Audio never enters git: `.gitignore` excludes every audio extension, because
recordings of people are personal data. This README is the only file here that
is tracked, so a fresh clone shows an empty folder and the instructions above.

The file must be a format libsndfile can open - wav or flac. For m4a, convert
first with afconvert, which ships with macOS:

    afconvert -f WAVE -d LEI16@16000 -c 1 recording.m4a recording.wav
