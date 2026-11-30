"""sma: the commands for people. `sma campaign` runs an agent on a tuning campaign; `sma dataset`
manages the public dataset. The agent's toolbox (also usable by hand) is `sma-tools`."""
import sys

USAGE = """usage: sma campaign DIR [options]     run an agent on a tuning campaign (sma campaign --help)
       sma dataset COMMAND [options]  the public dataset: pull, get, add-matrix, add-campaign, build, publish
                                      (sma dataset --help)"""


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "campaign":
        from .campaign import main as run
    elif argv and argv[0] == "dataset":
        from .dataset_cli import main as run
    else:
        print(USAGE)
        return 0 if argv[:1] in (["-h"], ["--help"]) else 2
    return run(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
