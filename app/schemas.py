from pydantic import BaseModel, Field, EmailStr
from typing import List, Dict, Optional
from datetime import datetime
from enum import Enum

class AnalyzeRequest(BaseModel):
    repo_url: str = Field(..., examples=["https://github.com/username/repo"])

class DetectedPattern(BaseModel):
    name: str
    present: bool
    confidence: float = 1.0
    evidence: Optional[Dict] = None

class AlgorithmPrediction(BaseModel):
    label: str
    confidence: float
    detected_by: str  # "ML" or "Rule-based" or "Hybrid"

class QualityMetrics(BaseModel):
    cyclomatic_complexity: float
    lines_of_code: int
    comment_ratio: float
    avg_function_length: float
    functions_count: int

class QualityScore(BaseModel):
    score: float  # 0-10
    grade: str  # A-F
    metrics: QualityMetrics

class InterviewQuestion(BaseModel):
    id: str
    pattern: str
    question: str
    difficulty: str  # "easy", "medium", "hard"
    question_type: str = "text"  # "text" or "code"
    expected_keywords: List[str]
    max_marks: float = 1.0
    function_name: Optional[str] = None  # For code questions
    test_cases: Optional[List[Dict]] = None  # For code questions

class AnalyzeResponse(BaseModel):
    repo_url: str
    status: str
    files_analyzed: int
    patterns: List[DetectedPattern]
    algorithm: AlgorithmPrediction
    quality: QualityScore
    questions: List[InterviewQuestion]

class AnswerItem(BaseModel):
    question_id: str
    answer_text: str

class EvaluateAnswersRequest(BaseModel):
    repo_url: str
    algorithm_confidence: float
    quality_score: float
    questions: List[InterviewQuestion]
    answers: List[AnswerItem]

class AnswerScore(BaseModel):
    question_id: str
    question_text: str
    question_type: str = "text"
    similarity: float
    marks_obtained: float
    max_marks: float
    feedback: str
    code_results: Optional[Dict] = None  # For code question results

class FinalResult(BaseModel):
    answer_scores: List[AnswerScore]
    component_scores: Dict[str, float]
    final_score: float
    grade: str
    feedback: List[str]
    strengths: List[str]
    improvements: List[str]

class UserRoleEnum(str, Enum):
    ADMIN = "admin"
    USER = "user"

class DifficultyEnum(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"

class QuestionTypeEnum(str, Enum):
    TEXT = "text"
    CODE = "code"

class TestStatusEnum(str, Enum):
    ANALYZING = "analyzing"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"

class UserSignup(BaseModel):
    email: EmailStr
    username: str
    password: str
    full_name: Optional[str] = None

class UserLogin(BaseModel):
    username: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"

class User(BaseModel):
    id: int
    email: str
    username: str
    full_name: Optional[str]
    role: UserRoleEnum
    is_active: bool
    created_at: datetime
    
    class Config:
        from_attributes = True

class QuestionCreate(BaseModel):
    pattern: str = Field(..., description="Algorithm or pattern category")
    question_text: str
    difficulty: DifficultyEnum
    question_type: QuestionTypeEnum = QuestionTypeEnum.TEXT
    expected_keywords: List[str]
    test_cases: Optional[List[Dict]] = None  # For code questions
    max_marks: float = 1.0

class QuestionUpdate(BaseModel):
    question_text: Optional[str] = None
    difficulty: Optional[DifficultyEnum] = None
    question_type: Optional[QuestionTypeEnum] = None
    expected_keywords: Optional[List[str]] = None
    test_cases: Optional[List[Dict]] = None
    max_marks: Optional[float] = None
    is_active: Optional[bool] = None

class QuestionResponse(BaseModel):
    id: int
    pattern: str
    question_text: str
    difficulty: str
    question_type: str
    expected_keywords: List[str]
    test_cases: Optional[List[Dict]] = None
    max_marks: float
    is_active: bool
    created_at: datetime
    
    class Config:
        from_attributes = True

class TestCreate(BaseModel):
    repo_url: str

class AnswerSubmit(BaseModel):
    question_id: int
    answer_text: Optional[str] = None
    is_skipped: bool = False

class TestResponse(BaseModel):
    id: int
    user_id: int
    repo_url: str
    status: TestStatusEnum
    files_analyzed: Optional[int]
    patterns_detected: Optional[List[DetectedPattern]]
    algorithms_detected: Optional[Dict]
    code_quality_score: Optional[float]
    code_quality_grade: Optional[str]
    current_question_index: int
    final_score: Optional[float]
    final_grade: Optional[str]
    started_at: datetime
    completed_at: Optional[datetime]
    
    class Config:
        from_attributes = True

class QuestionForTest(BaseModel):
    id: int
    pattern: str
    question_text: str
    difficulty: str
    max_marks: float
    
    class Config:
        from_attributes = True

class AnswerResponse(BaseModel):
    id: int
    question_id: int
    answer_text: Optional[str]
    similarity_score: Optional[float]
    marks_obtained: Optional[float]
    feedback: Optional[str]
    is_skipped: bool
    
    class Config:
        from_attributes = True
