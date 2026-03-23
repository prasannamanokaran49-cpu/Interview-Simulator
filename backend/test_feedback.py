import requests
import time

BASE_URL = "http://127.0.0.1:8000"

def test_feedback_flow():
    print("Starting feedback flow test...")
    
    # 1. Start Interview
    try:
        start_res = requests.post(f"{BASE_URL}/start_interview", json={"interview_type": "behavioral"})
        start_data = start_res.json()
        session_id = start_data.get("session_id")
        print(f"Session started: {session_id}")
    except Exception as e:
        print(f"Failed to start interview: {e}")
        return

    # 2. Submit Response with Emotion
    try:
        submit_payload = {
            "session_id": session_id,
            "response": "I handle pressure by prioritizing tasks and staying calm.",
            "emotion": "Happy"
        }
        submit_res = requests.post(f"{BASE_URL}/submit_response", json=submit_payload)
        print(f"Response submitted: {submit_res.status_code}")
    except Exception as e:
        print(f"Failed to submit response: {e}")
        return

    # 3. End Interview
    try:
        end_res = requests.post(f"{BASE_URL}/end_interview/{session_id}")
        feedback_data = end_res.json()
        print("Feedback received:")
        print(f"Score: {feedback_data.get('score')}")
        print(f"Speaking Feedback: {feedback_data.get('speaking_feedback')}")
        print(f"Expression Feedback: {feedback_data.get('expression_feedback')}")
        
        if feedback_data.get('speaking_feedback') and feedback_data.get('expression_feedback'):
            print("SUCCESS: New feedback sections present.")
        else:
            print("FAILURE: New feedback sections missing.")
            
    except Exception as e:
        print(f"Failed to end interview: {e}")

if __name__ == "__main__":
    # Wait a moment for server to ensure it's up
    time.sleep(2)
    test_feedback_flow()
