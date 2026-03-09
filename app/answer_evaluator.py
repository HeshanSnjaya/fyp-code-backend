from sentence_transformers import SentenceTransformer, util
from typing import List, Dict, Union, Any
from .schemas import InterviewQuestion, AnswerItem, AnswerScore
from .code_evaluator import code_evaluator
import torch

class AnswerEvaluator:
    """SBERT-based answer evaluator with code execution support"""
    
    def __init__(self):
        self.model = None
        self.loaded = False
        
    def load_model(self):
        """Load Sentence-BERT model"""
        if self.loaded:
            return
        
        try:
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            self.loaded = True
            print("✓ SBERT model loaded")
        except Exception as e:
            print(f"⚠ Could not load SBERT model: {e}")
    
    def evaluate_answer(
        self,
        question: Any,  # Can be database Question model or InterviewQuestion schema
        student_answer: str
    ) -> AnswerScore:
        """Evaluate a single answer using semantic similarity or code execution"""
        
        # Determine question type
        question_type = getattr(question, 'question_type', 'text')
        
        # Handle code questions
        if question_type == 'code':
            return self._evaluate_code_answer(question, student_answer)
        
        # Handle text questions (existing logic)
        return self._evaluate_text_answer(question, student_answer)
    
    def _evaluate_code_answer(
        self,
        question: Any,
        student_code: str
    ) -> AnswerScore:
        """Evaluate a code question by running test cases"""
        
        # Extract function name and test cases from question
        function_name = getattr(question, 'expected_keywords', [None])[0] if hasattr(question, 'expected_keywords') else None
        
        # For database Question models, function name might be in expected_keywords[0]
        # For InterviewQuestion schemas, we might have it as an attribute
        if hasattr(question, 'function_name'):
            function_name = question.function_name
        elif hasattr(question, 'expected_keywords') and question.expected_keywords:
            # Try to extract function name from keywords
            for kw in question.expected_keywords:
                if '_' in kw or kw.islower():  # Likely a function name
                    function_name = kw
                    break
        
        test_cases = getattr(question, 'test_cases', [])
        
        if not function_name:
            return AnswerScore(
                question_id=str(question.id),
                question_text=question.question_text,
                question_type="code",
                similarity=0.0,
                marks_obtained=0.0,
                max_marks=question.max_marks,
                feedback="Error: Function name not specified for code question.",
                code_results=None
            )
        
        if not test_cases:
            return AnswerScore(
                question_id=str(question.id),
                question_text=question.question_text,
                question_type="code",
                similarity=0.0,
                marks_obtained=0.0,
                max_marks=question.max_marks,
                feedback="Error: No test cases defined for code question.",
                code_results=None
            )
        
        # Evaluate the code
        results = code_evaluator.evaluate_code(
            code=student_code,
            test_cases=test_cases,
            function_name=function_name
        )
        
        # Calculate marks based on pass rate
        marks = question.max_marks * results["score"]
        
        return AnswerScore(
            question_id=str(question.id),
            question_text=question.question_text,
            question_type="code",
            similarity=results["pass_rate"],
            marks_obtained=round(marks, 2),
            max_marks=question.max_marks,
            feedback=results["feedback"],
            code_results=results
        )
    
    def _evaluate_text_answer(
        self,
        question: Any,
        student_answer: str
    ) -> AnswerScore:
        """Evaluate a text answer using semantic similarity (existing logic)"""
        
        if not self.loaded or not self.model:
            return self._fallback_evaluate(question, student_answer)
        
        try:
            # Create expected answer from keywords
            expected_text = " ".join(question.expected_keywords)
            
            # Compute embeddings
            emb1 = self.model.encode(student_answer, convert_to_tensor=True)
            emb2 = self.model.encode(expected_text, convert_to_tensor=True)
            
            # Cosine similarity
            similarity = util.cos_sim(emb1, emb2).item()
            similarity = max(0.0, min(1.0, similarity))  # Clamp to [0, 1]
            
            # Apply scoring rules
            if similarity >= 0.75:
                marks = question.max_marks
                feedback = "Excellent answer! Shows strong understanding."
            elif similarity >= 0.5:
                marks = question.max_marks * 0.6
                feedback = "Good answer, but could be more detailed."
            else:
                marks = question.max_marks * 0.2
                feedback = "Answer needs improvement. Review key concepts."
            
            return AnswerScore(
                question_id=str(question.id),
                question_text=question.question_text,
                question_type="text",
                similarity=round(similarity, 3),
                marks_obtained=round(marks, 2),
                max_marks=question.max_marks,
                feedback=feedback
            )
            
        except Exception as e:
            print(f"Evaluation error: {e}")
            return self._fallback_evaluate(question, student_answer)
    
    def _fallback_evaluate(
        self,
        question: Any,  # Can be database Question model or InterviewQuestion schema
        student_answer: str
    ) -> AnswerScore:
        """Simple keyword-based fallback evaluation"""
        
        answer_lower = student_answer.lower()
        keywords_found = sum(1 for kw in question.expected_keywords if kw.lower() in answer_lower)
        total_keywords = len(question.expected_keywords)
        
        similarity = keywords_found / max(total_keywords, 1)
        
        if similarity >= 0.6:
            marks = question.max_marks
            feedback = "Good answer with relevant keywords."
        elif similarity >= 0.3:
            marks = question.max_marks * 0.6
            feedback = "Partial answer. Include more details."
        else:
            marks = question.max_marks * 0.2
            feedback = "Answer lacks key concepts."
        
        return AnswerScore(
            question_id=str(question.id),
            question_text=question.question_text,
            question_type=getattr(question, 'question_type', 'text'),
            similarity=round(similarity, 3),
            marks_obtained=round(marks, 2),
            max_marks=question.max_marks,
            feedback=feedback
        )

# Global evaluator instance
evaluator = AnswerEvaluator()
