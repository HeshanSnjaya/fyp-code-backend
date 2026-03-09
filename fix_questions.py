#!/usr/bin/env python3
"""
Script to clear and reseed questions with correct JSON format
"""

from app.database import SessionLocal
from app.models import Question, Answer

def fix_questions():
    print("🔧 Fixing questions in database...")
    
    db = SessionLocal()
    
    try:
        # Delete all existing answers first (foreign key constraint)
        answer_count = db.query(Answer).delete()
        db.commit()
        print(f"✓ Deleted {answer_count} existing answers")
        
        # Delete all existing questions
        question_count = db.query(Question).delete()
        db.commit()
        print(f"✓ Deleted {question_count} existing questions")
        
        print("\nNow run: python seed_database.py")
        print("This will add all questions with the correct JSON format.")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    fix_questions()
