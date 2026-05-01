#!/bin/bash
echo "Installing dependencies..."
pip install -r requirements.txt
echo ""
echo "Starting Wine Tester → http://127.0.0.1:5000"
python app.py
