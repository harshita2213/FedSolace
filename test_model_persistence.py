"""
Test script to verify model persistence functionality.
This script checks if the saved model directory and files exist,
and whether the chatbot is allowed to use the saved model.
"""

import os
import json

# --- Define Paths --- #
# This script assumes it is run from the project root
project_root = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(project_root, "saved_models")
MODEL_PATH = os.path.join(MODEL_DIR, "federated_model.pt")
METADATA_PATH = os.path.join(MODEL_DIR, "metadata.json") 

print("🧪 Testing Model Persistence Setup")
print("==================================================")
print(f"📁 Checking saved models directory: {MODEL_DIR}")

if not os.path.exists(MODEL_DIR):
    print("📦 Saved models directory doesn't exist yet")
    print("   (Will be created automatically during first FL training)")
else:
    print("✅ Saved models directory exists")
    
    # Check for model file
    if os.path.exists(MODEL_PATH):
        try:
            file_size = os.path.getsize(MODEL_PATH)
            print("✅ Federated model file found!")
            print(f"   📊 Model file size: {file_size:,} bytes")
        except OSError as e:
            print(f"❌ Error accessing model file: {e}")
    else:
        print("❌ Federated model file not found!")
        
    # Check for metadata file
    if os.path.exists(METADATA_PATH):
        print("✅ Model metadata found!")
        try:
            with open(METADATA_PATH, 'r') as f:
                metadata = json.load(f)
            print(f"   ℹ️  Model saved at: {metadata.get('saved_at', 'N/A')}")
            if metadata.get("format_version", 1) < 2:
                print("   ⚠️  Saved by an older version of the project: the chatbot will not load it.")
                print("      Run federated training again to replace it.")
            else:
                metrics = metadata.get("metrics") or {}
                start = metadata.get("start_metrics") or {}
                print(f"   ℹ️  Rounds: {metadata.get('rounds')} | clients: {metadata.get('clients')}")
                if metrics.get("accuracy") is not None and start.get("accuracy") is not None:
                    print(f"   ℹ️  Server test accuracy: {metrics['accuracy']:.4f} (started from {start['accuracy']:.4f})")
                print(f"   ℹ️  Approved for the chatbot: {metadata.get('approved')} ({metadata.get('approval_reason')})")
        except (json.JSONDecodeError, OSError) as e:
            print(f"   ⚠️  Could not read metadata file: {e}")
    else:
        print("❌ Model metadata not found")

print("\n🔍 How it works:")
print("   - The FL server tests the global model after every round and saves it at the end.")
print("   - The model replaces federated_model.pt only if it tested at least as well as the model it started from.")
print("   - The chatbot loads an approved federated_model.pt automatically.")
