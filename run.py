#!/usr/bin/env python3
"""Development server:  python run.py [--host 0.0.0.0] [--port 5000]

For production use a WSGI server, e.g.  gunicorn "skychart_flask:create_app()"
"""
import argparse

from skychart_flask import create_app

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    create_app().run(host=a.host, port=a.port, debug=a.debug)
