#!/usr/bin/env python3
"""
Test script to verify that coding questions are always included
"""

import sys
sys.path.append('.')

from app.question_generator import generate_questions
from app.schemas import DetectedPattern, AlgorithmPrediction, QualityScore, QualityMetrics

def test_coding_question_mandatory():
    """Test various scenarios to ensure coding questions are always included"""
    
    print("=" * 70)
    print("Testing MANDATORY Coding Questions in Question Generation")
    print("=" * 70)
    
    test_scenarios = [
        {
            "name": "Scenario 1: Algorithm with coding template (merge_sort)",
            "algorithm": AlgorithmPrediction(label="merge_sort", confidence=0.95, detected_by="ML"),
            "patterns": [
                DetectedPattern(name="Sorting", present=True),
                DetectedPattern(name="Recursion", present=True)
            ]
        },
        {
            "name": "Scenario 2: Algorithm WITHOUT coding template (bfs)",
            "algorithm": AlgorithmPrediction(label="bfs", confidence=0.90, detected_by="ML"),
            "patterns": [
                DetectedPattern(name="Graph Algorithms", present=True),
                DetectedPattern(name="Queue", present=True)
            ]
        },
        {
            "name": "Scenario 3: Generic algorithm with Sorting pattern",
            "algorithm": AlgorithmPrediction(label="bubble_sort", confidence=0.85, detected_by="ML"),
            "patterns": [
                DetectedPattern(name="Sorting", present=True),
                DetectedPattern(name="Nested loops", present=True)
            ]
        },
        {
            "name": "Scenario 4: No matching patterns at all",
            "algorithm": AlgorithmPrediction(label="custom_algorithm", confidence=0.70, detected_by="Rule-based"),
            "patterns": [
                DetectedPattern(name="HashMap / Dictionary", present=True),
                DetectedPattern(name="Nested loops", present=True)
            ]
        },
        {
            "name": "Scenario 5: Recursion detected",
            "algorithm": AlgorithmPrediction(label="factorial", confidence=0.88, detected_by="Hybrid"),
            "patterns": [
                DetectedPattern(name="Recursion", present=True)
            ]
        }
    ]
    
    quality = QualityScore(
        score=7.5,
        grade="B",
        metrics=QualityMetrics(
            cyclomatic_complexity=5.0,
            lines_of_code=100,
            comment_ratio=0.15,
            avg_function_length=20.0,
            functions_count=5
        )
    )
    
    all_passed = True
    
    for i, scenario in enumerate(test_scenarios, 1):
        print(f"\n{'='*70}")
        print(f"Test {i}: {scenario['name']}")
        print(f"{'='*70}")
        print(f"Algorithm: {scenario['algorithm'].label} (confidence: {scenario['algorithm'].confidence})")
        print(f"Patterns: {[p.name for p in scenario['patterns'] if p.present]}")
        print()
        
        questions = generate_questions(
            scenario['patterns'],
            scenario['algorithm'],
            quality
        )
        
        code_questions = [q for q in questions if q.question_type == "code"]
        text_questions = [q for q in questions if q.question_type == "text"]
        
        print(f"📊 Generated Questions:")
        print(f"   Total: {len(questions)}")
        print(f"   Code Questions: {len(code_questions)}")
        print(f"   Text Questions: {len(text_questions)}")
        print()
        
        if len(code_questions) >= 1:
            print("✅ PASS: At least 1 coding question included")
            print("\n   Coding Questions:")
            for q in code_questions:
                print(f"   - [{q.pattern}] {q.question[:80]}...")
                print(f"     Function: {q.function_name}, Test cases: {len(q.test_cases) if q.test_cases else 0}")
        else:
            print("❌ FAIL: No coding questions included!")
            all_passed = False
        
        print("\n   Text Questions:")
        for q in text_questions[:3]:  # Show first 3
            print(f"   - [{q.pattern}] {q.question[:80]}...")
    
    print(f"\n{'='*70}")
    if all_passed:
        print("🎉 SUCCESS: All scenarios include at least 1 coding question!")
    else:
        print("⚠️  FAILURE: Some scenarios missing coding questions")
    print(f"{'='*70}\n")
    
    return all_passed

if __name__ == "__main__":
    success = test_coding_question_mandatory()
    sys.exit(0 if success else 1)
