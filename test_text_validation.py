#!/usr/bin/env python3
"""
Test script to verify code evaluator handles text submissions
"""

import sys
sys.path.append('.')

from app.code_evaluator import CodeEvaluator

def test_text_submissions():
    """Test various invalid submissions"""
    evaluator = CodeEvaluator()
    
    test_cases = [
        {
            "input": [[5, 2, 8, 1, 9]],
            "expected_output": [1, 2, 5, 8, 9]
        }
    ]
    
    print("=" * 60)
    print("Testing Code Evaluator with Invalid Submissions")
    print("=" * 60)
    
    # Test 1: Plain text (invalid syntax)
    print("\n1️⃣  Test: Plain English text")
    print("-" * 60)
    plain_text = "This is just a normal text answer explaining bubble sort"
    result = evaluator.evaluate_code(plain_text, test_cases, "bubble_sort")
    print(f"Valid Syntax: {result['valid_syntax']}")
    print(f"Error: {result['syntax_error']}")
    print(f"Feedback: {result['feedback']}")
    print(f"Score: {result['score']}")
    
    # Test 2: Valid Python but no function
    print("\n2️⃣  Test: Valid Python but no function definition")
    print("-" * 60)
    no_function = "x = 5\ny = 10\nprint(x + y)"
    result = evaluator.evaluate_code(no_function, test_cases, "bubble_sort")
    print(f"Valid Syntax: {result['valid_syntax']}")
    print(f"Function Found: {result['function_found']}")
    print(f"Error: {result['syntax_error']}")
    print(f"Feedback: {result['feedback']}")
    print(f"Score: {result['score']}")
    
    # Test 3: Function with wrong name
    print("\n3️⃣  Test: Function with wrong name")
    print("-" * 60)
    wrong_name = """
def sort_array(arr):
    return sorted(arr)
"""
    result = evaluator.evaluate_code(wrong_name, test_cases, "bubble_sort")
    print(f"Valid Syntax: {result['valid_syntax']}")
    print(f"Function Found: {result['function_found']}")
    print(f"Error: {result['syntax_error']}")
    print(f"Feedback: {result['feedback']}")
    print(f"Score: {result['score']}")
    
    # Test 4: Correct function with correct implementation
    print("\n4️⃣  Test: Correct implementation")
    print("-" * 60)
    correct_code = """
def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr
"""
    result = evaluator.evaluate_code(correct_code, test_cases, "bubble_sort")
    print(f"Valid Syntax: {result['valid_syntax']}")
    print(f"Function Found: {result['function_found']}")
    print(f"Passed: {result['passed_count']}/{result['total_count']}")
    print(f"Score: {result['score']}")
    print(f"Feedback: {result['feedback']}")
    
    print("\n" + "=" * 60)
    print("✅ All validation tests completed!")
    print("=" * 60)

if __name__ == "__main__":
    test_text_submissions()
