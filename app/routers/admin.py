from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List
from ..database import get_db
from ..models import Question, User
from ..schemas import QuestionCreate, QuestionUpdate, QuestionResponse
from ..auth import get_current_admin

router = APIRouter(prefix="/api/admin", tags=["Admin"])

@router.post("/questions", response_model=QuestionResponse, status_code=status.HTTP_201_CREATED)
def create_question(
    question_data: QuestionCreate,
    current_user: User = Depends(get_current_admin),
    db: Session = Depends(get_db)
):
    question = Question(
        pattern=question_data.pattern,
        question_text=question_data.question_text,
        difficulty=question_data.difficulty,
        expected_keywords=question_data.expected_keywords,
        max_marks=question_data.max_marks,
        created_by=current_user.id
    )
    
    db.add(question)
    db.commit()
    db.refresh(question)
    
    return question

@router.get("/questions", response_model=List[QuestionResponse])
def get_all_questions(
    pattern: str = None,
    difficulty: str = None,
    is_active: bool = None,
    skip: int = 0,
    limit: int = 100,
    current_user: User = Depends(get_current_admin),
    db: Session = Depends(get_db)
):
    query = db.query(Question)
    
    if pattern:
        query = query.filter(Question.pattern == pattern)
    if difficulty:
        query = query.filter(Question.difficulty == difficulty)
    if is_active is not None:
        query = query.filter(Question.is_active == is_active)
    
    questions = query.offset(skip).limit(limit).all()
    return questions

@router.get("/questions/{question_id}", response_model=QuestionResponse)
def get_question(
    question_id: int,
    current_user: User = Depends(get_current_admin),
    db: Session = Depends(get_db)
):
    question = db.query(Question).filter(Question.id == question_id).first()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Question not found"
        )
    return question

@router.put("/questions/{question_id}", response_model=QuestionResponse)
def update_question(
    question_id: int,
    question_data: QuestionUpdate,
    current_user: User = Depends(get_current_admin),
    db: Session = Depends(get_db)
):
    question = db.query(Question).filter(Question.id == question_id).first()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Question not found"
        )
    
    update_data = question_data.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(question, key, value)
    
    db.commit()
    db.refresh(question)
    
    return question

@router.delete("/questions/{question_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_question(
    question_id: int,
    current_user: User = Depends(get_current_admin),
    db: Session = Depends(get_db)
):
    question = db.query(Question).filter(Question.id == question_id).first()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Question not found"
        )
    
    db.delete(question)
    db.commit()
    
    return None

@router.get("/patterns", response_model=List[str])
def get_patterns(
    current_user: User = Depends(get_current_admin),
    db: Session = Depends(get_db)
):
    patterns = db.query(Question.pattern).distinct().all()
    return [p[0] for p in patterns]
