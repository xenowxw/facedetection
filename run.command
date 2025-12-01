#!/bin/bash
# Face Recognition App Launcher (macOS Double-Click Version)
cd "$(dirname "$0")"
source venv/bin/activate
python3 main.py
read -p "Press Enter to close..."

