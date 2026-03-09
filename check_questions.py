from app.database import SessionLocal
from app.models import Question

db = SessionLocal()
questions = db.query(Question).all()

code_questions = [q for q in questions if hasattr(q, 'question_type') and q.question_type and 'code' in str(q.question_type).lower()]
text_questions = [q for q in questions if not (hasattr(q, 'question_type') and q.question_type and 'code' in str(q.question_type).lower())]

print("=" * 60)
print("Database Verification - Coding Questions")
print("=" * 60)
print(f"\n✓ Text Questions: {len(text_questions)}")
print(f"✓ Code Questions: {len(code_questions)}")
print(f"✓ Total: {len(questions)}")

if code_questions:
    print(f"\n📝 Coding Questions:")
    for q in code_questions:
        print(f"  - {q.pattern}: {q.question_text[:50]}...")
        print(f"    Marks: {q.max_marks}, Difficulty: {q.difficulty}")

db.close()
print("\n✅ Verification complete!")
