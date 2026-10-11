"""
app.py
------
Runs the DeepfakeLens web app.

    python app.py                      # http://127.0.0.1:5000 (waitress)
    python app.py --host 0.0.0.0       # listen on all interfaces (containers)
    python app.py --dev                # Flask development server

Configuration is read from environment variables (see .env.example).
"""

import argparse
import logging
import os

from src.web import create_app


def main():
    parser = argparse.ArgumentParser(description="DeepfakeLens web server")
    parser.add_argument("--host", default=os.environ.get("DFL_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", os.environ.get("DFL_PORT", 5000))))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("DFL_SERVER_THREADS", 4)),
                        help="waitress worker threads (concurrent requests)")
    parser.add_argument("--dev", action="store_true", help="use the Flask development server")
    args = parser.parse_args()

    logging.basicConfig(level=os.environ.get("DFL_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = create_app()

    if args.dev:
        app.run(host=args.host, port=args.port, debug=False)
    else:
        from waitress import serve
        logging.getLogger("deepfakelens.web").info("Serving on http://%s:%d", args.host, args.port)
        serve(app, host=args.host, port=args.port, threads=args.threads)


if __name__ == "__main__":
    main()
