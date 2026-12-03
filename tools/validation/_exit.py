# -*- coding: utf-8 -*-
"""How every script here ends, as kudio's command line does: 0 when every
difference is within its tolerance, 1 when one is past it, 2 when there is
nothing to compare, and 130 when it is stopped with Ctrl+C.

A script's main() returns 0, 1 or 2 itself. An error it did not see coming,
a ZIP that is not the one it asks for, say, also ends it with 2, on one line
that names the script, the exception and its message. ``-v`` on the command
line, or KUDIO_TRACEBACK=1 in the environment, prints the traceback above
that line.

A script calls it last, and only when it is run, not imported::

    if __name__ == '__main__':
        from _exit import run
        run(main)
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

#: taken off the command line before the script reads its own arguments
VERBOSE = ('-v', '--verbose')


def run(main) -> None:
    """Call *main* and exit with what it returns."""
    script = Path(sys.argv[0]).name
    verbose = any(flag in sys.argv[1:] for flag in VERBOSE)
    sys.argv[1:] = [arg for arg in sys.argv[1:] if arg not in VERBOSE]
    verbose = verbose or os.environ.get('KUDIO_TRACEBACK', '') not in ('', '0')
    try:
        code = main()
    except KeyboardInterrupt:
        print(f"\n{script}: stopped", file=sys.stderr)
        sys.exit(130)
    except Exception as error:      # SystemExit, argparse's 2 among them, goes through
        if verbose:
            traceback.print_exc()
        # one line, even for a message that runs over several
        message = ' '.join(str(error).split())
        print(f"{script}: {type(error).__name__}: {message}"
              + ('' if verbose else ' (-v shows the traceback)'), file=sys.stderr)
        sys.exit(2)
    sys.exit(code)
