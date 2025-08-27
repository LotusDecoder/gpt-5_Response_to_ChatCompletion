#!/bin/bash
cd /workspace
exec uvicorn src.api_server.api_server:app --host 0.0.0.0 --port 8000 --reload --reload-dir /workspace/src 