# Usage (from anywhere):  source env.sh
# Puts the two track packages on PYTHONPATH so `python -m tracka...` and
# `python -m trackb...` work from the repository root, where data/, models/,
# runs/ and results/ live. All commands in the READMEs are run from the root.
_CS5489_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export PYTHONPATH="$_CS5489_ROOT/track_a:$_CS5489_ROOT/track_b:$_CS5489_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$_CS5489_ROOT"
