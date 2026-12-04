#!/usr/bin/env bash
# Stop the chat window and engine (same as closing the window): SIGTERM the GUI, which closes the engine's stdin.
pkill -TERM -f "chat_gui.py" && echo "stopped" || echo "not running"
