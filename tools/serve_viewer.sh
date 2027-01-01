#!/usr/bin/env bash
# Serve viewer/ on a free local port (127.0.0.1 only) and print the URL. Rebuild data first with
#   python tools/build_viewer.py data/T243_9Mjc534HGfP outputs/T243 viewer/data/T243
PY=/home/abansal/miniconda3/envs/pano-pc/bin/python
cd "$(dirname "$0")/../viewer"
PORT=${PORT:-$($PY -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")}
nohup $PY -m http.server "$PORT" --bind 127.0.0.1 > ../logs/viewer_server.log 2>&1 &
echo "viewer: http://127.0.0.1:$PORT/index.html  (server pid $!)"
