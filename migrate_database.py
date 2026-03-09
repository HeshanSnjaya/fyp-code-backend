#!/usr/bin/env python3
"""
Database migration script for adding coding questions support
This script updates existing databases to support the new question_type field
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from app.database import SessionLocal, engine
from app.models import Base, Question, QuestionType
from sqlalchemy import inspect, text

def check_column_exists(table_name: str, column_name: str) -> bool:
    """Check if a column exists in a table"""
    inspector = inspect(engine)
    columns = [col['name'] for col in inspector.get_columns(table_name)]
    return column_name in columns

def migrate_database():
    """Migrate database to support coding questions"""
    print("🔄 Starting database migration for coding questions...")
    
    db = SessionLocal()
    
    try:
        # Check if question_type column exists
        has_question_type = check_column_exists('questions', 'question_type')
        has_test_cases = check_column_exists('questions', 'test_cases')
        
        if has_question_type and has_test_cases:
            print("✓ Database already has coding questions support")
            
            # Update existing questions to have question_type = 'text'
            result = db.execute(
                text("UPDATE questions SET question_type = 'text' WHERE question_type IS NULL")
            )
            db.commit()
            
            if result.rowcount > 0:
                print(f"✓ Updated {result.rowcount} existing questions to 'text' type")
            
            return True
        
        print("❌ Database schema is missing new columns")
        print("\nOptions:")
        print("1. Drop and recreate database (RECOMMENDED for development)")
        print("2. Manual migration (for production)")
        
        print("\nRecommended steps:")
        print("1. Backup your current database if needed:")
        print("   copy code_evaluator.db code_evaluator.db.backup")
        print("\n2. Remove the old database:")
        print("   Remove-Item code_evaluator.db")
        print("\n3. Run the seed script:")
        print("   python seed_database.py")
        
        return False
        
    except Exception as e:
        print(f"❌ Migration error: {e}")
        db.rollback()
        return False
    finally:
        db.close()

def verify_migration():
    """Verify that the migration was successful"""
    print("\n🔍 Verifying migration...")
    
    db = SessionLocal()
    
    try:
        # Check for code questions
        code_questions = db.query(Question).filter(
            Question.question_type == QuestionType.CODE
        ).count()
        
        text_questions = db.query(Question).filter(
            Question.question_type == QuestionType.TEXT
        ).count()
        
        total_questions = db.query(Question).count()
        
        print(f"\n📊 Database Status:")
        print(f"   Total questions: {total_questions}")
        print(f"   Text questions: {text_questions}")
        print(f"   Code questions: {code_questions}")
        
        if code_questions == 0:
            print("\n⚠ Warning: No code questions found!")
            print("   Run 'python seed_database.py' to add code questions")
            return False
        
        # Show sample code question
        sample = db.query(Question).filter(
            Question.question_type == QuestionType.CODE
        ).first()
        
        if sample:
            print(f"\n✓ Sample code question found:")
            print(f"   Pattern: {sample.pattern}")
            print(f"   Question: {sample.question_text[:70]}...")
            print(f"   Max Marks: {sample.max_marks}")
            print(f"   Test Cases: {len(sample.test_cases) if sample.test_cases else 0} cases")
        
        print("\n✅ Migration verification complete!")
        return True
        
    except Exception as e:
        print(f"❌ Verification error: {e}")
        return False
    finally:
        db.close()

if __name__ == "__main__":
    print("=" * 60)
    print("Database Migration: Coding Questions Support")
    print("=" * 60)
    
    # Run migration
    success = migrate_database()
    
    if success:
        # Verify
        verify_migration()
    
    print("\n" + "=" * 60)
    print("Migration script completed")
    print("=" * 60)
