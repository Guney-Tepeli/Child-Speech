# Public cleanup

The repository was made public on 18 December 2026. This file lists what is
left to make it read well as a public project. Each item says what to do, why,
and how to know it is done. Delete this file when the list is empty.

Already done before going public, so nobody needs to redo it:

- Commit e-mails were rewritten to GitHub `noreply` addresses, and one broken
  author name (a `git config` command pasted into the name) was fixed. This
  rewrote the history: **anyone with a clone from before 18 December 2026 must
  clone again**. A pull or rebase onto the new `main` will not work cleanly.
- No audio file has ever been committed (checked across the whole history);
  `.gitignore` keeps it that way.

## 1. Decide whether the speaker tables may stay public (do this first)

`DiarizationYENİİİ/After Encoding/speakers.csv` and `speakers_evidence.csv`
list every child clip with its transcript (the filename) and a speaker label
such as `01_M_native` (speaker number, sex, native language). These are
pseudonymous data about minors, derived from the 222-clip corpus.

ToDo.md item 3 already says the consent and licence of that corpus are not
recorded anywhere. Settle that first:

- If the consent covers publishing derived metadata, write one sentence in
  README.md naming the corpus, its source and its terms. Done.
- If it does not, or nobody can say, the two files must leave the **history**,
  not only the latest commit. Deleting them in a new commit leaves them
  readable in every earlier commit. Ask the repository owner: this needs
  `git filter-repo --path <file> --invert-paths` and a force-push.

## 2. Add a licence

There is no `LICENSE` file, so legally nobody may reuse the code. Pick one
(MIT is the usual choice for thesis code) and add it through GitHub's
"Add file → Create new file → LICENSE" template. Say in README.md that the
licence covers the code only, not any corpus or recording.

## 3. Rename the folders — done 18 December 2026

Done with `git mv`; every note and script now uses the new names. The table
below is kept as a record of the old names.

The folder names are working names and read badly to a visitor. Suggested:

| Now | Rename to |
| --- | --- |
| `DiarizationYENİİİ/` | `diarization/` |
| `DiarizationYENİİİ/After Encoding/` | `diarization/child_adult/` |
| `Final Diarization/` | `preprocessing/` |
| `Excel Tabloları/` | `literature/` |

Use `git mv` so the history follows the files. The Python scripts do not
name these folders, but the notes do: Structure.md (9 places), Mistakes.md
(3), ToDo.md (2), README.md (1) and Algorithms.md (1). Find them with
`git grep -n "DiarizationYEN\|Excel Tablo\|Final Diarization\|After Encoding"`.
Done when that command prints nothing and the scripts still run from their new
folders.

## 4. Turn the spreadsheets into Markdown

`Dataset - Algorithms.xlsx`, `Important Articles.xlsx` and
`algoritmalar tablosu.xlsx` cannot be read on GitHub without downloading them.
Convert each sheet to a Markdown table in `literature/` (one `.md` per
workbook) and keep or delete the `.xlsx` as you prefer. `algoritmalar
tablosu.xlsx` is the only Turkish file name left; give its Markdown version an
English name.

## 5. Make the README work for a first-time visitor

The README is written as a working log for the two of us (dates, "what was done
on 7 September"). A visitor needs, at the top:

- two or three sentences: the problem, the approach, the current state;
- the current result in one line (the WavLM linear baseline on SEP-28k, from
  `reports/baseline_wavlm_sep28k.json`);
- how to run it: environment, where the data goes (`src/data/README.md`),
  which script to start with;
- a note that the audio is not in the repository and why.

Keep the existing sections below that; move the dated logs further down or
into a `docs/log.md`.

## 6. Check the SEP-28k terms

`reports/baseline_wavlm_sep28k.json` and `src/download_sep28k.py` use
SEP-28k. Publishing results and a download script is normally fine, but read
the dataset's terms once and name the licence in README.md next to the result.
