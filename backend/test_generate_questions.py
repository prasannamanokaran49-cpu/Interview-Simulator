#!/usr/bin/env python3

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import generate_initial_questions

def test_generate_questions():
    """Test the generate_initial_questions function with different interview types."""

    interview_types = ["technical", "behavioral", "system_design", "data_science", "aptitude"]

    print("Testing generate_initial_questions function...")
    print("=" * 50)

    for interview_type in interview_types:
        print(f"\nTesting interview type: {interview_type}")
        try:
            questions = generate_initial_questions(interview_type)
            print(f"Generated {len(questions)} questions:")
            for i, q in enumerate(questions[:3], 1):  # Show first 3 questions
                print(f"  {i}. {q}")
            if len(questions) > 3:
                print(f"  ... and {len(questions) - 3} more")
        except Exception as e:
            print(f"Error for {interview_type}: {str(e)}")

    print("\n" + "=" * 50)
    print("Testing complete.")

if __name__ == "__main__":
    test_generate_questions()
