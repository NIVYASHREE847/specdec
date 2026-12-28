"""Keep baseline.serve's background process supervised as the container's workload.

Accepts the same model/GPU/vLLM flags as `python -m baseline.serve start`.
Container-local GPU 0 maps to the device reserved by Compose.
"""
import argparse
import signal
import sys

from baseline import serve


def main():
    args = sys.argv[1:]
    split = args.index("--") if "--" in args else len(args)
    parser = argparse.ArgumentParser(description=__doc__)
    serve.add_serve_args(parser)
    cfg = serve.config_from_args(parser.parse_args(args[:split]), args[split + 1:])
    cfg.host = "0.0.0.0"

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    proc = None
    try:
        proc = serve.start(cfg)
        return proc.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        serve.stop(cfg.port, proc)


if __name__ == "__main__":
    sys.exit(main())
