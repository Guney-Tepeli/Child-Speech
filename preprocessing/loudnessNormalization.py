"""Stage 3 of the preprocessing chain, on its own: loudness normalisation.

child_v2_step2_speech/  ->  child_v2_final/

This is a thin entry point. The work is done by 3in1.py, which is imported
rather than copied, so this script and the full chain can never drift apart on
the target loudness or the soft clip.

Each file is measured with an ITU-R BS.1770 integrated loudness meter, gained
to the target, and passed through a tanh soft clip at 0.99 instead of a
limiter.
"""

import importlib
import sys
from pathlib import Path

# "3in1" starts with a digit, so it cannot be written as an import statement.
sys.path.insert(0, str(Path(__file__).resolve().parent))
chain = importlib.import_module("3in1")

if __name__ == "__main__":
    print(f"Stage 3/3: loudness normalisation, target={chain.TARGET_LUFS} LUFS")
    print(f"  {chain.SPEECH_OUTPUT_FOLDER}")
    print(f"  -> {chain.FINAL_OUTPUT_FOLDER}")

    chain.run_loudness_normalization(
        chain.SPEECH_OUTPUT_FOLDER, chain.FINAL_OUTPUT_FOLDER
    )

    print(f"\nDone. Corpus is in {chain.FINAL_OUTPUT_FOLDER}")
