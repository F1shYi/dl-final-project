"""Generate one clip from the command line with any sampling method (names: common/methods.py).

    python -I -m generate --text "warm lo-fi piano" --set duration=10 --out base.flac          # MusicGen as released
    python -I -m generate --method clipped+zn+delay --text "pop ballad with piano" --melody tune.wav \
                          --set duration=10 --out clipped.flac                                 # all three components
    python -I -m generate --method adaptive --text "pop ballad" --melody tune.wav \
                          --set duration=10 lambda_max=3 tau=0.05 --out adaptive.flac          # the proposal
"""
import argparse
import ast

from common import methods
from common.audio import load_audio, save_audio
from common.seeding import seed_all
from infer_base import load_models


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", default="vanilla", type=methods.argument,
                        help="e.g. vanilla, static+zn+delay, clipped+zn+delay, adaptive")
    parser.add_argument("--model", default="facebook/musicgen-melody")
    parser.add_argument("--text", required=True, help="text description")
    parser.add_argument("--melody", help="audio file whose melody (chromagram) conditions the generation")
    parser.add_argument("--out", required=True, help="output file (.flac or .wav)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                        help="hyper-parameters of the method, e.g. duration=10 cfg_coef=3 clip=0.25")
    args = parser.parse_args()

    hparams = {name: ast.literal_eval(value) for name, value in (item.split("=", 1) for item in args.set)}
    sampler = methods.build(args.method, load_models(args.model), **hparams)
    melody, melody_sr = load_audio(args.melody) if args.melody else (None, None)
    seed_all(args.seed)
    wav = sampler.generate([args.text], None if melody is None else [melody], melody_sr)
    save_audio(args.out, wav[0], sampler.sample_rate)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
