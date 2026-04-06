#!/bin/bash
echo "start the agent"
cd "$(dirname "$0")"
source venv/bin/activate
python3 tutor_agent.py
