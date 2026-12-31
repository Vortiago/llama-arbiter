"""The backend table, for the launch scripts (bin/common.sh, bin/run-lib.sh).

    python3 -m router.rows             one "name port script [VAR=value ...]"
                                       line for each backend this machine starts
    python3 -m router.rows card-model  the model whose backends start: the
                                       one on the card

The table is the router's own (ROUTER_BACKENDS). A table the router refuses
exits 1 with the router's message.
"""
import os, sys
from .backends import card_loaded, launch_rows, models_in, read_table, run_dir


def main(argv, env):
    table, _, _ = read_table(env)
    if argv == ["card-model"]:
        models, default = models_in(table, env)
        print(card_loaded(run_dir(env), models, default) or "")
    elif not argv:
        for line in launch_rows(table, env):
            print(line)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:], os.environ)
