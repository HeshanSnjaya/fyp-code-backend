#!/usr/bin/env python3
"""
Script to verify test_cases format
"""

from app.database import SessionLocal
from app.models import Question, QuestionType

def verify_test_cases_format():
    print("🔍 Checking test_cases format...\n")
    
    db = SessionLocal()
    
    try:
        # Get all code questions
        code_questions = db.query(Question).filter(
            Question.question_type == QuestionType.CODE
        ).all()
        
        all_correct = True
        for q in code_questions:
            test_cases = q.test_cases
            
            # Check if test_cases is a list (correct) or string (incorrect)
            if isinstance(test_cases, str):
                print(f"✗ Question {q.id}: test_cases is STRING (incorrect)")
                all_correct = False
            elif isinstance(test_cases, list):
                print(f"✓ Question {q.id} ({q.pattern}): test_cases is LIST with {len(test_cases)} test cases")
                # Check first test case structure
                if test_cases and isinstance(test_cases[0], dict):
                    print(f"  Sample: input={test_cases[0].get('input')}, expected={test_cases[0].get('expected_output')}")
            else:
                print(f"✗ Question {q.id}: test_cases is UNKNOWN TYPE: {type(test_cases)}")
                all_correct = False
        
        print()
        if all_correct:
            print("✅ All test_cases are correctly formatted as lists!")
        else:
            print("❌ Some test_cases are still strings - needs fixing")
        
    except Exception as e:
        print(f"✗ Error: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    verify_test_cases_format()
