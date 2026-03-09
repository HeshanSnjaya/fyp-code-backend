from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Text, ForeignKey, JSON, Enum
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import enum
from .database import Base

class UserRole(str, enum.Enum):
    ADMIN = "admin"
    USER = "user"

class DifficultyLevel(str, enum.Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"

class QuestionType(str, enum.Enum):
    TEXT = "text"
    CODE = "code"

class TestStatus(str, enum.Enum):
    ANALYZING = "analyzing"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    username = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255))
    role = Column(Enum(UserRole), default=UserRole.USER)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    tests = relationship("Test", back_populates="user")

class Question(Base):
    __tablename__ = "questions"
    
    id = Column(Integer, primary_key=True, index=True)
    pattern = Column(String(100), nullable=False, index=True)
    question_text = Column(Text, nullable=False)
    difficulty = Column(Enum(DifficultyLevel), nullable=False)
    question_type = Column(Enum(QuestionType), default=QuestionType.TEXT, nullable=False)
    expected_keywords = Column(JSON, nullable=False)
    test_cases = Column(JSON, nullable=True)  # For code questions
    max_marks = Column(Float, default=1.0)
    is_active = Column(Boolean, default=True)
    created_by = Column(Integer, ForeignKey("users.id"))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    answers = relationship("Answer", back_populates="question")

class Test(Base):
    __tablename__ = "tests"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    repo_url = Column(String(1000), nullable=False)
    status = Column(Enum(TestStatus), default=TestStatus.ANALYZING)
    
    files_analyzed = Column(Integer)
    patterns_detected = Column(JSON)
    algorithms_detected = Column(JSON)
    code_quality_score = Column(Float)
    code_quality_grade = Column(String(5))
    code_metrics = Column(JSON)
    
    selected_questions = Column(JSON)
    current_question_index = Column(Integer, default=0)
    
    component_scores = Column(JSON)
    final_score = Column(Float)
    final_grade = Column(String(5))
    feedback = Column(JSON)
    
    started_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True))
    
    user = relationship("User", back_populates="tests")
    answers = relationship("Answer", back_populates="test", cascade="all, delete-orphan")

class Answer(Base):
    __tablename__ = "answers"
    
    id = Column(Integer, primary_key=True, index=True)
    test_id = Column(Integer, ForeignKey("tests.id"), nullable=False)
    question_id = Column(Integer, ForeignKey("questions.id"), nullable=False)
    answer_text = Column(Text)
    similarity_score = Column(Float)
    marks_obtained = Column(Float)
    feedback = Column(Text)
    is_skipped = Column(Boolean, default=False)
    answered_at = Column(DateTime(timezone=True), server_default=func.now())
    
    test = relationship("Test", back_populates="answers")
    question = relationship("Question", back_populates="answers")
