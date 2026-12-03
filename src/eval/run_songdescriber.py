"""Song Describer benchmark (real-audio melodies): generate runs of a guidance method.

    python -I -m eval.run_songdescriber --split explore --method static+zn --grid cfg_coef=1,1.5,3
    python -I -m eval.run_songdescriber --split final   --method static+zn --grid cfg_coef=1,1.5,3

Every clip is a 10 s excerpt of a real track: its chromagram, extracted by MusicGen's own conditioner
(demucs stems -> chroma), is the melody condition and the track's caption is the text prompt; see
eval/data_songdescriber.py and eval/prepare_data.py. `explore` = 50 excerpts, `final` = the other 656.
"""
import argparse

from eval import runner


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--split", choices=["explore", "final"], default="explore")
    args, rest = parser.parse_known_args()
    runner.cli(f"sdd_{args.split}", rest)


if __name__ == "__main__":
    main()
