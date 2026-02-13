"""
API Testing Script
==================
Quick script to test all API endpoints of the Gait Emotion Recognition system.
"""

import requests
import json
import sys
from pathlib import Path

# Configuration
BASE_URL = "http://localhost:8000"
TIMEOUT = 10

def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")

def test_health():
    """Test the health endpoint."""
    print_section("Testing Health Endpoint")
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=TIMEOUT)
        response.raise_for_status()
        data = response.json()
        print(f"✅ Health Check: {data['status']}")
        print(f"   Model Loaded: {data['model_loaded']}")
        print(f"   Device: {data['device']}")
        print(f"   Emotion Classes: {', '.join(data['emotion_classes'])}")
        return True
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False

def test_model_info():
    """Test the model info endpoint."""
    print_section("Testing Model Info Endpoint")
    try:
        response = requests.get(f"{BASE_URL}/model/info", timeout=TIMEOUT)
        response.raise_for_status()
        data = response.json()
        print(f"✅ Model Info Retrieved:")
        print(f"   Architecture: {data['architecture']}")
        print(f"   Parameters: {data['parameters']:,}")
        print(f"   Input Shape: {data['input_shape']}")
        print(f"   Sequence Length: {data['sequence_length']}")
        print(f"   Frame Size: {data['frame_size']}")
        print(f"   CNN Filters: {data['cnn_filters']}")
        print(f"   LSTM Hidden: {data['lstm_hidden']}")
        print(f"   LSTM Layers: {data['lstm_layers']}")
        return True
    except Exception as e:
        print(f"❌ Model info failed: {e}")
        return False

def test_video_prediction():
    """Test video prediction endpoint."""
    print_section("Testing Video Prediction Endpoint")
    
    # Check if there are any sample videos
    dataset_dir = Path("dataset/raw_videos")
    sample_video = None
    
    if dataset_dir.exists():
        for emotion_dir in dataset_dir.iterdir():
            if emotion_dir.is_dir():
                videos = list(emotion_dir.glob("*.mp4")) + list(emotion_dir.glob("*.avi"))
                if videos:
                    sample_video = videos[0]
                    break
    
    if sample_video and sample_video.exists():
        print(f"📹 Testing with video: {sample_video.name}")
        try:
            with open(sample_video, 'rb') as f:
                files = {'file': (sample_video.name, f, 'video/mp4')}
                response = requests.post(
                    f"{BASE_URL}/predict/video",
                    files=files,
                    timeout=30
                )
                response.raise_for_status()
                data = response.json()
                
                print(f"✅ Prediction Result:")
                print(f"   Status: {data['status']}")
                if data.get('emotion'):
                    print(f"   Emotion: {data['emotion']}")
                    print(f"   Confidence: {data['confidence']:.2%}")
                    print(f"   Probabilities:")
                    for emotion, prob in data['probabilities'].items():
                        print(f"      {emotion}: {prob:.2%}")
                return True
        except Exception as e:
            print(f"❌ Video prediction failed: {e}")
            return False
    else:
        print("⚠️  No sample videos found in dataset/raw_videos/")
        print("   Skipping video prediction test")
        return None

def test_reset_buffer():
    """Test buffer reset endpoint."""
    print_section("Testing Buffer Reset Endpoint")
    try:
        response = requests.post(f"{BASE_URL}/predict/reset", timeout=TIMEOUT)
        response.raise_for_status()
        data = response.json()
        print(f"✅ Buffer Reset: {data['status']}")
        print(f"   Message: {data['message']}")
        return True
    except Exception as e:
        print(f"❌ Buffer reset failed: {e}")
        return False

def test_swagger_docs():
    """Test if Swagger docs are accessible."""
    print_section("Testing API Documentation")
    try:
        response = requests.get(f"{BASE_URL}/docs", timeout=TIMEOUT)
        response.raise_for_status()
        print(f"✅ Swagger Docs: Accessible at {BASE_URL}/docs")
        return True
    except Exception as e:
        print(f"❌ Swagger docs failed: {e}")
        return False

def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("  🧠 Gait Emotion Recognition API - Test Suite")
    print("="*60)
    print(f"\nTesting API at: {BASE_URL}")
    
    results = {
        "Health Check": test_health(),
        "Model Info": test_model_info(),
        "Swagger Docs": test_swagger_docs(),
        "Buffer Reset": test_reset_buffer(),
        "Video Prediction": test_video_prediction(),
    }
    
    # Summary
    print_section("Test Summary")
    passed = sum(1 for v in results.values() if v is True)
    failed = sum(1 for v in results.values() if v is False)
    skipped = sum(1 for v in results.values() if v is None)
    total = len(results)
    
    for test_name, result in results.items():
        if result is True:
            status = "✅ PASSED"
        elif result is False:
            status = "❌ FAILED"
        else:
            status = "⚠️  SKIPPED"
        print(f"{status:12} - {test_name}")
    
    print(f"\n{'='*60}")
    print(f"Total: {total} | Passed: {passed} | Failed: {failed} | Skipped: {skipped}")
    print(f"{'='*60}\n")
    
    if failed > 0:
        print("⚠️  Some tests failed. Please check the API server.")
        sys.exit(1)
    else:
        print("✅ All tests passed successfully!")
        print(f"\n🌐 Access the web UI at: {BASE_URL}")
        print(f"📚 API Documentation: {BASE_URL}/docs")
        sys.exit(0)

if __name__ == "__main__":
    main()
