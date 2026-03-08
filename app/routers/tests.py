from fastapi import APIRouter, Depends, HTTPException, status, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List
from datetime import datetime
import os
from ..database import get_db
from ..models import Test, Question, Answer, User, TestStatus
from ..schemas import (
    TestCreate, TestResponse, AnswerSubmit, AnswerResponse,
    QuestionForTest, DetectedPattern
)
from ..auth import get_current_user
from ..github_fetch import clone_repository, collect_python_files, read_source_files, _force_remove_directory, _sanitize_dirname
from ..ast_analyzer import analyze_ast_patterns
from ..ml_classifier import classifier
from ..quality_scorer import calculate_code_metrics, calculate_quality_score
from ..answer_evaluator import evaluator
from ..settings import settings
import random

router = APIRouter(prefix="/api/tests", tags=["Tests"])

def analyze_repository_task(test_id: int, repo_url: str, db: Session):
    local_path = None
    try:
        test = db.query(Test).filter(Test.id == test_id).first()
        if not test:
            return
        
        local_path = clone_repository(repo_url)
        py_files = collect_python_files(local_path)
        
        if not py_files:
            test.status = TestStatus.FAILED
            db.commit()
            return
        
        sources = read_source_files(py_files)
        ast_features = analyze_ast_patterns(sources)
        
        combined_code = "\n\n".join(sources.values())[:5000]
        algo_label, algo_confidence = classifier.predict(combined_code)
        
        # Pass full code for better pattern detection
        patterns_list = _create_patterns_from_analysis(ast_features, algo_label, combined_code)
        
        metrics = calculate_code_metrics(sources, ast_features)
        quality = calculate_quality_score(metrics)
        
        questions = _select_questions_for_test(db, patterns_list, algo_label)
        
        test.files_analyzed = len(sources)
        test.patterns_detected = [p.dict() for p in patterns_list]
        test.algorithms_detected = {
            "label": algo_label,
            "confidence": algo_confidence
        }
        test.code_quality_score = quality.score
        test.code_quality_grade = quality.grade
        test.code_metrics = metrics.dict()
        test.selected_questions = [{"id": q.id, "pattern": q.pattern} for q in questions]
        test.status = TestStatus.READY
        
        db.commit()
        
    except Exception as e:
        print(f"Analysis error: {e}")
        test = db.query(Test).filter(Test.id == test_id).first()
        if test:
            test.status = TestStatus.FAILED
            db.commit()
    finally:
        # Clean up cloned repository after analysis
        if local_path:
            try:
                _force_remove_directory(local_path)
                print(f"Cleaned up repository cache: {local_path}")
            except Exception as e:
                print(f"Warning: Could not clean up {local_path}: {e}")

def _create_patterns_from_analysis(ast_features: dict, algo_label: str, code: str = "") -> List[DetectedPattern]:
    """Create pattern list using ML label, AST features, and keyword analysis"""
    patterns = []
    code_lower = code.lower()
    
    # Sorting - check both ML label and keywords
    sorting_keywords = ["merge_sort", "mergesort", "merge(", "quicksort", "quick_sort", 
                       "bubble_sort", "heapsort", "insertion", ".sort(", "sorted("]
    sorting_algos = ["Sorting", "merge_sort", "quick_sort", "bubble_sort"]
    
    is_sorting_ml = any(algo in algo_label for algo in sorting_algos)
    is_sorting_keyword = any(word in code_lower for word in sorting_keywords)
    is_sorting = is_sorting_ml or is_sorting_keyword
    
    sorting_confidence = 0.90 if is_sorting_ml and is_sorting_keyword else (0.85 if is_sorting_ml else 0.75)
    patterns.append(DetectedPattern(
        name="Sorting",
        present=is_sorting,
        confidence=sorting_confidence if is_sorting else 0.0,
        evidence={"source": "ML Classifier + Keywords" if is_sorting_ml and is_sorting_keyword 
                 else ("ML Classifier" if is_sorting_ml else "Keyword Analysis")} if is_sorting else None
    ))
    
    # Searching - check both ML label and keywords
    searching_keywords = ["binary_search", "binary search", "linear_search", "search("]
    searching_algos = ["Searching", "binary_search", "linear_search"]
    
    is_searching_ml = any(algo in algo_label for algo in searching_algos)
    is_searching_keyword = any(word in code_lower for word in searching_keywords)
    is_searching = is_searching_ml or is_searching_keyword
    
    patterns.append(DetectedPattern(
        name="Searching",
        present=is_searching,
        confidence=0.85 if is_searching else 0.0,
        evidence={"source": "ML Classifier + Keywords" if is_searching_ml and is_searching_keyword 
                 else ("ML Classifier" if is_searching_ml else "Keyword Analysis")} if is_searching else None
    ))
    
    # Recursion - from AST analysis (most reliable)
    patterns.append(DetectedPattern(
        name="Recursion",
        present=ast_features["has_recursion"],
        confidence=1.0 if ast_features["has_recursion"] else 0.0,
        evidence={"source": "AST Analysis"} if ast_features["has_recursion"] else None
    ))
    
    # Dynamic Programming
    dp_keywords = ["dp[", "memo[", "cache", "dynamic", "fibonacci", "knapsack", "tabulation"]
    is_dp_ml = "Dynamic Programming" in algo_label
    is_dp_keyword = any(word in code_lower for word in dp_keywords)
    is_dp = is_dp_ml or is_dp_keyword
    
    patterns.append(DetectedPattern(
        name="Dynamic Programming",
        present=is_dp,
        confidence=0.85 if is_dp else 0.0,
        evidence={"source": "ML Classifier" if is_dp_ml else "Keyword Analysis"} if is_dp else None
    ))
    
    # Greedy Algorithms
    greedy_keywords = ["greedy", "interval", "activity", "huffman"]
    is_greedy_ml = "Greedy" in algo_label
    is_greedy_keyword = any(word in code_lower for word in greedy_keywords)
    is_greedy = is_greedy_ml or is_greedy_keyword
    
    patterns.append(DetectedPattern(
        name="Greedy Algorithms",
        present=is_greedy,
        confidence=0.85 if is_greedy else 0.0,
        evidence={"source": "ML Classifier" if is_greedy_ml else "Keyword Analysis"} if is_greedy else None
    ))
    
    # Graph Algorithms
    graph_keywords = ["graph", "bfs", "dfs", "dijkstra", "adjacency", "vertex", "edge"]
    is_graph = any(word in code_lower for word in graph_keywords) or "Graph" in algo_label
    
    patterns.append(DetectedPattern(
        name="Graph Algorithms",
        present=is_graph,
        confidence=0.80 if is_graph else 0.0,
        evidence={"source": "Keyword Analysis"} if is_graph else None
    ))
    
    # Tree Algorithms
    tree_keywords = ["tree", "binary tree", "bst", "treenode", "inorder", "preorder", "postorder"]
    is_tree = any(word in code_lower for word in tree_keywords)
    
    patterns.append(DetectedPattern(
        name="Tree Algorithms",
        present=is_tree,
        confidence=0.80 if is_tree else 0.0,
        evidence={"source": "Keyword Analysis"} if is_tree else None
    ))
    
    # String Algorithms
    string_keywords = ["substring", "palindrome", "regex", "pattern match", "kmp", "rabin"]
    is_string = any(word in code_lower for word in string_keywords)
    
    patterns.append(DetectedPattern(
        name="String Algorithms",
        present=is_string,
        confidence=0.75 if is_string else 0.0,
        evidence={"source": "Keyword Analysis"} if is_string else None
    ))
    
    # Backtracking
    backtrack_keywords = ["backtrack", "permutation", "combination", "n-queen", "sudoku"]
    is_backtrack = any(word in code_lower for word in backtrack_keywords)
    
    patterns.append(DetectedPattern(
        name="Backtracking",
        present=is_backtrack,
        confidence=0.80 if is_backtrack else 0.0,
        evidence={"source": "Keyword Analysis"} if is_backtrack else None
    ))
    
    return patterns

def _select_questions_for_test(db: Session, patterns: List[DetectedPattern], algo_label: str, max_questions: int = 5):
    selected = []
    pattern_names = [p.name for p in patterns if p.present]
    
    for pattern_name in pattern_names:
        questions = db.query(Question).filter(
            Question.pattern == pattern_name,
            Question.is_active == True
        ).all()
        
        if questions:
            easy = [q for q in questions if q.difficulty.value == "easy"]
            medium = [q for q in questions if q.difficulty.value == "medium"]
            hard = [q for q in questions if q.difficulty.value == "hard"]
            
            if easy:
                selected.append(random.choice(easy))
            if medium and len(selected) < max_questions:
                selected.append(random.choice(medium))
            if hard and len(selected) < max_questions:
                selected.append(random.choice(hard))
            
            if len(selected) >= max_questions:
                break
    
    while len(selected) < 3:
        fallback = db.query(Question).filter(Question.is_active == True).order_by(Question.id).first()
        if fallback and fallback not in selected:
            selected.append(fallback)
        else:
            break
    
    return selected[:max_questions]

@router.post("/", response_model=TestResponse, status_code=status.HTTP_201_CREATED)
def create_test(
    test_data: TestCreate,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # Create new test (old tests are kept as history)
    test = Test(
        user_id=current_user.id,
        repo_url=test_data.repo_url,
        status=TestStatus.ANALYZING
    )
    
    db.add(test)
    db.commit()
    db.refresh(test)
    
    background_tasks.add_task(analyze_repository_task, test.id, test_data.repo_url, db)
    
    return test

@router.get("/", response_model=List[TestResponse])
def get_my_tests(
    skip: int = 0,
    limit: int = 20,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    tests = db.query(Test).filter(
        Test.user_id == current_user.id
    ).order_by(Test.started_at.desc()).offset(skip).limit(limit).all()
    
    return tests

@router.get("/{test_id}", response_model=TestResponse)
def get_test(
    test_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    test = db.query(Test).filter(
        Test.id == test_id,
        Test.user_id == current_user.id
    ).first()
    
    if not test:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Test not found"
        )
    
    return test

@router.get("/{test_id}/questions", response_model=List[QuestionForTest])
def get_test_questions(
    test_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    test = db.query(Test).filter(
        Test.id == test_id,
        Test.user_id == current_user.id
    ).first()
    
    if not test:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test not found")
    
    if test.status not in [TestStatus.READY, TestStatus.IN_PROGRESS, TestStatus.COMPLETED]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Test not ready")
    
    question_ids = [q["id"] for q in test.selected_questions] if test.selected_questions else []
    questions = db.query(Question).filter(Question.id.in_(question_ids)).all()
    
    return questions

@router.post("/{test_id}/start")
def start_test(
    test_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    test = db.query(Test).filter(
        Test.id == test_id,
        Test.user_id == current_user.id
    ).first()
    
    if not test:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test not found")
    
    if test.status != TestStatus.READY:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Test not ready")
    
    test.status = TestStatus.IN_PROGRESS
    test.current_question_index = 0
    db.commit()
    
    return {"message": "Test started", "status": "in_progress"}

@router.get("/{test_id}/answers")
def get_test_answers(
    test_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get all answers for a test with question details"""
    test = db.query(Test).filter(
        Test.id == test_id,
        Test.user_id == current_user.id
    ).first()
    
    if not test:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test not found")
    
    answers = db.query(Answer).filter(Answer.test_id == test_id).all()
    
    result = []
    for answer in answers:
        question = db.query(Question).filter(Question.id == answer.question_id).first()
        if question:
            result.append({
                "question_id": answer.question_id,
                "question_text": question.question_text,
                "pattern": question.pattern,
                "difficulty": question.difficulty.value,
                "answer_text": answer.answer_text,
                "similarity_score": answer.similarity_score,
                "marks_obtained": answer.marks_obtained,
                "max_marks": question.max_marks,
                "feedback": answer.feedback,
                "is_skipped": answer.is_skipped
            })
    
    return result

@router.post("/{test_id}/answers", response_model=AnswerResponse)
def submit_answer(
    test_id: int,
    answer_data: AnswerSubmit,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    test = db.query(Test).filter(
        Test.id == test_id,
        Test.user_id == current_user.id
    ).first()
    
    if not test:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test not found")
    
    if test.status != TestStatus.IN_PROGRESS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Test not in progress")
    
    question = db.query(Question).filter(Question.id == answer_data.question_id).first()
    if not question:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Question not found")
    
    existing_answer = db.query(Answer).filter(
        Answer.test_id == test_id,
        Answer.question_id == answer_data.question_id
    ).first()
    
    if existing_answer:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Answer already submitted")
    
    similarity = 0.0
    marks = 0.0
    feedback = ""
    
    if not answer_data.is_skipped and answer_data.answer_text:
        score = evaluator.evaluate_answer(question, answer_data.answer_text)
        similarity = score.similarity
        marks = score.marks_obtained
        feedback = score.feedback
    else:
        feedback = "Question skipped"
    
    answer = Answer(
        test_id=test_id,
        question_id=answer_data.question_id,
        answer_text=answer_data.answer_text,
        similarity_score=similarity,
        marks_obtained=marks,
        feedback=feedback,
        is_skipped=answer_data.is_skipped
    )
    
    db.add(answer)
    test.current_question_index += 1
    db.commit()
    db.refresh(answer)
    
    return answer

@router.post("/{test_id}/complete")
def complete_test(
    test_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    test = db.query(Test).filter(
        Test.id == test_id,
        Test.user_id == current_user.id
    ).first()
    
    if not test:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Test not found")
    
    answers = db.query(Answer).filter(Answer.test_id == test_id).all()
    
    # Calculate answer score (0-10 scale)
    total_marks = sum(a.marks_obtained for a in answers if not a.is_skipped)
    max_marks = sum(db.query(Question).filter(Question.id == a.question_id).first().max_marks 
                    for a in answers)
    
    answer_percentage = (total_marks / max_marks * 100) if max_marks > 0 else 0
    answer_score = answer_percentage / 10  # Convert 0-100 to 0-10
    
    # Get component scores (all on 0-10 scale)
    code_quality = test.code_quality_score or 0  # Already 0-10
    algo_confidence = test.algorithms_detected.get("confidence", 0) if test.algorithms_detected else 0
    algo_score = algo_confidence * 10  # Convert 0-1 to 0-10 (for display only, not in final score)
    
    # Calculate weighted final score
    # Code Quality: 60%, Answers: 40%
    # Algorithm/Pattern detection is used only for question selection, not scoring
    final_score = (0.6 * code_quality + 0.4 * answer_score)
    
    # Assign letter grade
    if final_score >= 9:
        grade = "A"
    elif final_score >= 7.5:
        grade = "B"
    elif final_score >= 6:
        grade = "C"
    elif final_score >= 4:
        grade = "D"
    else:
        grade = "F"
    
    # Store component scores
    test.component_scores = {
        "code_quality": round(code_quality, 2),
        "answer_evaluation": round(answer_score, 2),
        "algorithm_correctness": round(algo_score, 2),  # Stored for reference only
        "weighted_code_quality": round(0.6 * code_quality, 2),
        "weighted_answers": round(0.4 * answer_score, 2)
    }
    test.final_score = round(final_score, 2)
    test.final_grade = grade
    test.status = TestStatus.COMPLETED
    test.completed_at = datetime.utcnow()
    
    feedback_data = _generate_feedback(code_quality, algo_score, answer_score, answers)
    test.feedback = feedback_data
    
    db.commit()
    
    return {
        "message": "Test completed",
        "final_score": test.final_score,
        "grade": test.final_grade,
        "component_scores": test.component_scores
    }

def _generate_feedback(quality: float, algorithm: float, answer: float, answers: list):
    feedback = []
    strengths = []
    improvements = []
    
    if quality >= 8:
        strengths.append("Excellent code quality with good structure")
    elif quality >= 6:
        feedback.append("Code quality is acceptable but has room for improvement")
    else:
        improvements.append("Focus on improving code quality")
    
    if algorithm >= 7:
        strengths.append("Algorithm choice and implementation are solid")
    else:
        improvements.append("Review algorithm fundamentals")
    
    if answer >= 7:
        strengths.append("Strong theoretical understanding demonstrated")
    elif answer >= 5:
        feedback.append("Decent understanding but needs more depth")
    else:
        improvements.append("Study core concepts more thoroughly")
    
    return {
        "feedback": feedback,
        "strengths": strengths,
        "improvements": improvements
    }
