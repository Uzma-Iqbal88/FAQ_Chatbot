import os
import json
import sys

# Add current directory to path so we can import app.py logic
sys.path.append(os.getcwd())

try:
    from app import chat_engine
    print("✅ Logic import successful.")
except Exception as e:
    print(f"❌ Error importing app.py: {e}")
    sys.exit(1)

def run_test(query):
    print(f"\n--- Testing Query: '{query}' ---")
    try:
        answer, conf, source = chat_engine(query)
        print(f"Source: {source}")
        print(f"Confidence: {conf}%")
        print(f"Answer: {answer[:100]}...")
    except Exception as e:
        print(f"❌ Error during test: {e}")

# Test 1: Greeting
run_test("Hello")

# Test 2: FAQ Match
run_test("What is NLP?")

# Test 3: Generative Match (should trigger API)
run_test("Who is the president of USA?")
