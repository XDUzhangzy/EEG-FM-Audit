"""Random-initialized frozen-backbone baseline using the shared cached LP pipeline."""

from cached_lp import main as run_cached_lp, parse_args


def main():
    args = parse_args()
    args.initialization = "random_init"
    run_cached_lp(args)


if __name__ == "__main__":
    main()
