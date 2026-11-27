"""
scripts/prepare_public_benchmark.py

REWRITTEN: This script has been rewritten to remove all Edge-TTS, speech synthesis,
and backchannel generation capabilities. It now contains only a stub that exits
with an error, to prevent accidental use.

No TTS, synthesized speech, or fabricated benchmark data can be generated from this file.

Official evaluation will use authentic public data only. See docs/ for the
approved IndicVoices selection report and pending benchmark design.
"""

import sys

def main():
    print(
        "ERROR: This script has been disabled.\n"
        "       prepare_public_benchmark.py previously contained Edge-TTS / synthesized\n"
        "       backchannel generation which is prohibited under the project integrity rules.\n"
        "       It has been rewritten to a safe no-op stub.\n"
        "\n"
        "       Official benchmark preparation requires authentic audio from an approved\n"
        "       public corpus (e.g. IndicVoices). See docs/INDICVOICES_SELECTION_REPORT.md\n"
        "       and await user approval before any benchmark pipeline is built."
    )
    sys.exit(1)

if __name__ == "__main__":
    main()
