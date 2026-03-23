import requests

BASE = "http://127.0.0.1:8000"

def main():
    start = requests.post(f"{BASE}/start_interview", json={"interview_type": "technical"}).json()
    sid = start["session_id"]
    print("Start Q1:", start["question"])
    i = 0
    while True:
        i += 1
        resp = requests.post(f"{BASE}/submit_response", json={"session_id": sid, "response": f"ans {i}", "emotion": "Neutral"}).json()
        print(f"Submit {i} -> done={resp.get('done')} next='{resp.get('question')}'")
        if resp.get("done"):
            fb = requests.post(f"{BASE}/end_interview/{sid}").json()
            print("Feedback sections:", "question_metrics" in fb, "speaking_feedback" in fb, "expression_feedback" in fb)
            print("Metrics count:", len(fb.get("question_metrics", [])))
            break

if __name__ == "__main__":
    main()
