#!/usr/bin/env python3
"""
Test AI endpoints and health status.
Run after starting server: uvicorn app:app --reload
"""
import requests
import json
import os
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "http://localhost:8000"

def test_health():
    """Test /health endpoint."""
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=10)
        print("HEALTH:", r.status_code, r.json())
        return r.json()
    except Exception as e:
        print(f"Health check failed: {e}")
        return None

def test_assistant_chat():
    """Test /assistant_chat."""
    try:
        data = {"
