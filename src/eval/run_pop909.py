"""POP909 melody benchmark: generate runs of a guidance method.

    python -I -m eval.run_pop909 --split explore --method static   --grid cfg_coef=1,2,3,5
    python -I -m eval.run_pop909 --split explore --method adaptive --grid lambda_max=3,5,8 tau=0.05,0.2
    python -I -m eval.run_pop909 --split final   --method static   --grid cfg_coef=1,2,3,5

`explore` = 50 songs for all exploratory experiments; `final` = the other 859 songs, held out for the final
comparison of the converged configurations.

Every clip is a 10 s excerpt of a POP909 MELODY track (given to the model as chromagram) with a text prompt
from the Song Describer captions; see eval/data_pop909.py and eval/prepare_data.py for the protocol.
"""
import argparse

from eval import runner


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--split", choices=["explore", "final"], default="explore")
    args, rest = parser.parse_known_args()
    runner.cli(f"pop909_{args.split}", rest)


if __name__ == "__main__":
    main()
