"""Stage 2 of the preprocessing chain, on its own: voice activity detection.

child_v2_step1_noise/  ->  child_v2_step2_speech/

This is a thin entry point. The work is done by 3in1.py, which is imported
rather than copied, so this script and the full chain can never drift apart on
the VAD thresholds or the gating mode.

The stage runs after noise reduction, not before it. Gating first leaves
noisereduce estimating its noise profile from digital silence, which is the
bug that made the original chain cut into the speech; see Mistakes.md item 1.
"""

import importlib
import sys
from pathlib import Path

# "3in1" starts with a digit, so it cannot be written as an import statement.
sys.path.insert(0, str(Path(__file__).resolve().parent))
chain = importlib.import_module("3in1")

if __name__ == "__main__":
    print(f"Stage 2/3: speech detection, threshold={chain.VAD_THRESHOLD}")
    print(f"  {chain.NOISE_OUTPUT_FOLDER}")
    print(f"  -> {chain.SPEECH_OUTPUT_FOLDER}")

    chain.run_speech_detection(
        chain.NOISE_OUTPUT_FOLDER, chain.SPEECH_OUTPUT_FOLDER
    )

    print("\nDone. Next stage: python3 loudnessNormalization.py")
