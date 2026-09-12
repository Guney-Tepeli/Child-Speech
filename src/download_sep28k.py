"""Download SEP-28k one episode at a time, cut its clips, discard the episode.

Apple's own scripts (corpora/sep28k/ml-stuttering-events-dataset) download
every episode first and cut clips afterwards, which needs 32 GB of episode
audio on disk at once. Only the 3-second clips are ever used, and they total
about 2.6 GB. This script keeps at most one episode per worker on disk: fetch,
decode to 16 kHz mono, cut every labelled clip, delete the episode.

The clips are written exactly where and how Apple's extract_clips.py writes
them, so anything built against the official layout works unchanged:

    clips/<Show>/<EpId>/<Show>_<EpId>_<ClipId>.wav

It also needs nothing outside the project venv: curl ships with macOS, and
ffmpeg comes from the imageio-ffmpeg package rather than a system install.

Podcast URLs from 2021 have not all survived. Nothing here hides that: every
episode that fails is written to failed_episodes.csv with the reason, and the
final line reports clips written against clips labelled.

Usage:
    python src/download_sep28k.py                   # everything
    python src/download_sep28k.py --limit 1         # one episode, to test
    python src/download_sep28k.py --workers 4

Re-running is safe: an episode whose clips all exist is skipped.
"""

import argparse
import csv
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
SEP_DIR = ROOT / "corpora" / "sep28k"
REPO_DIR = SEP_DIR / "ml-stuttering-events-dataset"
SR = 16000
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def load_episodes(path):
    """Episode table. Apple's file is ', '-separated with no header."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = [p.strip() for p in line.rstrip("\n").split(", ")]
            if len(parts) < 5:
                continue
            rows.append({"url": parts[2], "show": parts[-2], "ep": parts[-1]})
    return rows


def load_labels(path):
    labels = pd.read_csv(path, dtype={"EpId": str}, skipinitialspace=True)
    labels["Show"] = labels["Show"].str.strip()
    labels["EpId"] = labels["EpId"].str.strip()
    return labels


def clip_path(clips_dir, show, ep, clip_id):
    return clips_dir / show / ep / f"{show}_{ep}_{clip_id}.wav"


def fetch(url, dest):
    """Download with curl. Redirects followed, HTTP errors treated as failure."""
    result = subprocess.run(
        ["curl", "-L", "--fail", "--silent", "--show-error",
         "--retry", "3", "--retry-delay", "5",
         "--connect-timeout", "30", "--max-time", "3600",
         "-A", "Mozilla/5.0", "-o", str(dest), url],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"curl {result.returncode}: {result.stderr.strip()[:200]}")
    if dest.stat().st_size < 10_000:
        raise RuntimeError(f"download too small ({dest.stat().st_size} bytes)")


def decode(src):
    """Decode any audio file to 16 kHz mono int16, same as Apple's ffmpeg call."""
    result = subprocess.run(
        [FFMPEG, "-nostdin", "-loglevel", "error", "-i", str(src),
         "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg: {result.stderr.decode(errors='replace').strip()[:200]}")
    return np.frombuffer(result.stdout, dtype=np.int16)


def process_episode(episode, ep_labels, clips_dir, tmp_root):
    show, ep = episode["show"], episode["ep"]
    wanted = [clip_path(clips_dir, show, ep, c) for c in ep_labels["ClipId"]]
    if wanted and all(p.exists() for p in wanted):
        return show, ep, len(wanted), 0, "skipped"

    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        src = Path(tmp) / "episode"
        fetch(episode["url"], src)
        audio = decode(src)
    # The episode file is gone here; only the decoded array is in memory.

    written = short = 0
    (clips_dir / show / ep).mkdir(parents=True, exist_ok=True)
    for row, path in zip(ep_labels.itertuples(index=False), wanted):
        clip = audio[int(row.Start):int(row.Stop)]
        # A clip past the end means the file online differs from the one
        # Apple labelled. Keep it out rather than write a truncated clip.
        if len(clip) != int(row.Stop) - int(row.Start):
            short += 1
            continue
        wavfile.write(path, SR, clip)
        written += 1
    return show, ep, written, short, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, default=REPO_DIR / "SEP-28k_episodes.csv")
    ap.add_argument("--labels", type=Path, default=REPO_DIR / "SEP-28k_labels.csv")
    ap.add_argument("--clips", type=Path, default=SEP_DIR / "clips")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None,
                    help="process only the first N episodes")
    args = ap.parse_args()

    episodes = load_episodes(args.episodes)
    labels = load_labels(args.labels)
    if args.limit:
        episodes = episodes[:args.limit]

    by_episode = {k: g for k, g in labels.groupby(["Show", "EpId"])}
    tmp_root = SEP_DIR / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    args.clips.mkdir(parents=True, exist_ok=True)

    todo = [(e, by_episode.get((e["show"], e["ep"]))) for e in episodes]
    todo = [(e, g) for e, g in todo if g is not None]
    n_labelled = sum(len(g) for _, g in todo)
    print(f"{len(todo)} episodes with labels, {n_labelled} clips labelled", flush=True)

    failures, total_written, total_short = [], 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_episode, e, g, args.clips, tmp_root): e
                   for e, g in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            e = futures[fut]
            try:
                show, ep, written, short, status = fut.result()
                total_written += written
                total_short += short
                note = f" ({short} past end of file)" if short else ""
                print(f"[{i}/{len(todo)}] {show} {ep}: {status}, {written} clips{note}",
                      flush=True)
            except Exception as exc:
                failures.append({"show": e["show"], "ep": e["ep"],
                                 "url": e["url"], "error": str(exc)})
                print(f"[{i}/{len(todo)}] {e['show']} {e['ep']}: FAILED {exc}", flush=True)

    fail_path = SEP_DIR / "failed_episodes.csv"
    with open(fail_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["show", "ep", "url", "error"])
        writer.writeheader()
        writer.writerows(failures)

    on_disk = sum(1 for _ in args.clips.rglob("*.wav"))
    print(f"\nepisodes failed: {len(failures)} (see {fail_path})")
    print(f"clips past end of file: {total_short}")
    print(f"clips on disk: {on_disk} of {n_labelled} labelled")
    tmp_root.rmdir() if not any(tmp_root.iterdir()) else None
    return 0 if on_disk else 1


if __name__ == "__main__":
    sys.exit(main())
