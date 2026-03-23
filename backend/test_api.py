import requests
import json

BASE_URL = "http://localhost:8001"

def test_start_interview_without_questions():
    data = {"interview_type": "technical"}
    response = requests.post(f"{BASE_URL}/start_interview", json=data)
    print("Start Interview without questions:")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.json() if response.status_code == 200 else None

def test_start_interview_with_questions():
    data = {
        "interview_type": "technical",
        "questions": ["What is Python?", "Explain variables in Python.", "How do you handle errors?"]
    }
    response = requests.post(f"{BASE_URL}/start_interview", json=data)
    print("\nStart Interview with questions:")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.json() if response.status_code == 200 else None

def test_submit_response(session_id, response_text):
    data = {"session_id": session_id, "response": response_text}
    api_response = requests.post(f"{BASE_URL}/submit_response", json=data)
    print(f"\nSubmit Response for session {session_id}:")
    print(f"Status: {api_response.status_code}")
    print(f"Response: {api_response.json()}")
    return api_response.json() if api_response.status_code == 200 else None

def test_end_interview(session_id):
    response = requests.post(f"{BASE_URL}/end_interview/{session_id}")
    print(f"\nEnd Interview for session {session_id}:")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")

if __name__ == "__main__":
    # Test start interview without custom questions
    result1 = test_start_interview_without_questions()
    if result1:
        session_id1 = result1['session_id']
        # Submit a response
        test_submit_response(session_id1, "I am a software developer with 5 years experience.")
        # End interview
        test_end_interview(session_id1)

    # Test start interview with custom questions
    result2 = test_start_interview_with_questions()
    if result2:
        session_id2 = result2['session_id']
        print(f"\nFirst question: {result2['question']}")
        # Submit a response
        next_q = test_submit_response(session_id2, "Python is a programming language.")
        if next_q:
            print(f"Next question: {next_q['question']}")
        # End interview
        test_end_interview(session_id2)
