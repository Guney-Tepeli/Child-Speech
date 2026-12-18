"""Stage 1 of the preprocessing chain, on its own: background noise reduction.

child/  ->  child_v2_step1_noise/

This is a thin entry point. The work is done by 3in1.py, which is imported
rather than copied, so this script and the full chain can never drift apart on
the settings that matter - prop_decrease, the sample rate, and the float32
audio path.

Run 3in1.py to do all three stages in one go. Use this when only the noise
stage needs redoing.
"""

import importlib
import sys
from pathlib import Path

# "3in1" starts with a digit, so it cannot be written as an import statement.
sys.path.insert(0, str(Path(__file__).resolve().parent))
chain = importlib.import_module("3in1")

if __name__ == "__main__":
    print(f"Stage 1/3: noise reduction, prop_decrease={chain.PROP_DECREASE}")
    print(f"  {chain.INPUT_FOLDER}")
    print(f"  -> {chain.NOISE_OUTPUT_FOLDER}")

    chain.run_noise_reduction(chain.INPUT_FOLDER, chain.NOISE_OUTPUT_FOLDER)

    print("\nDone. Next stage: python3 speech_detection.py")
