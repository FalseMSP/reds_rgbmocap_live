"""Live face expression worker for the Live app; runs in the base ExMR Python."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from mocap.runtime_registry import activate

if __name__ == '__main__':
    try:
        activate(root, 'exmr')
    except (ValueError, OSError, RuntimeError) as error:
        import json
        sys.stdout.write(json.dumps({'type': 'error', 'message': str(error)}) + '\n')
        sys.stdout.flush()
        raise SystemExit(1) from None
    from mocap.live_face import main
    raise SystemExit(main(sys.argv[1:]))
