from typing import List, Dict
from .schemas import InterviewQuestion, DetectedPattern, AlgorithmPrediction, QualityScore
import random

# Question templates organized by pattern
QUESTION_TEMPLATES = {
    "Sorting": [
        {
            "question": "Explain the time complexity of your sorting algorithm in best, average, and worst cases.",
            "difficulty": "medium",
            "keywords": ["time complexity", "O(n log n)", "O(n^2)", "best case", "worst case"],
            "question_type": "text"
        },
        {
            "question": "What is the space complexity of your sorting implementation and why?",
            "difficulty": "medium",
            "keywords": ["space complexity", "in-place", "auxiliary space", "O(n)", "O(1)"],
            "question_type": "text"
        },
        {
            "question": "Is your sorting algorithm stable? Explain what stability means and why it matters.",
            "difficulty": "hard",
            "keywords": ["stable", "unstable", "equal elements", "relative order"],
            "question_type": "text"
        }
    ],
    "Searching": [
        {
            "question": "Explain how your search algorithm works step-by-step.",
            "difficulty": "easy",
            "keywords": ["binary search", "linear search", "divide", "comparison", "target"],
            "question_type": "text"
        },
        {
            "question": "What is the time complexity of your search algorithm and what conditions must be met?",
            "difficulty": "medium",
            "keywords": ["O(log n)", "O(n)", "sorted", "prerequisite", "time complexity"],
            "question_type": "text"
        }
    ],
    "Recursion": [
        {
            "question": "What is the base case in your recursive function and why is it necessary?",
            "difficulty": "easy",
            "keywords": ["base case", "termination", "prevents infinite", "recursion stops"]
        },
        {
            "question": "Explain the call stack behavior of your recursive function with an example.",
            "difficulty": "hard",
            "keywords": ["call stack", "stack frames", "unwinding", "depth", "memory"]
        },
        {
            "question": "What is the time and space complexity of your recursive solution?",
            "difficulty": "medium",
            "keywords": ["time complexity", "space complexity", "stack depth", "recursive calls"]
        }
    ],
    "Dynamic Programming": [
        {
            "question": "Identify the overlapping subproblems in your solution and explain how memoization helps.",
            "difficulty": "hard",
            "keywords": ["overlapping subproblems", "memoization", "cache", "recomputation", "optimization"]
        },
        {
            "question": "What is the optimal substructure property in your DP solution?",
            "difficulty": "hard",
            "keywords": ["optimal substructure", "subproblem", "optimal solution", "build up"]
        }
    ],
    "Greedy Algorithms": [
        {
            "question": "Explain the greedy choice property and why it works for this problem.",
            "difficulty": "hard",
            "keywords": ["greedy choice", "locally optimal", "globally optimal", "proof"]
        }
    ],
    "Nested loops": [
        {
            "question": "What is the time complexity introduced by your nested loops?",
            "difficulty": "medium",
            "keywords": ["O(n^2)", "O(n^3)", "nested", "quadratic", "cubic"]
        },
        {
            "question": "Can you reduce the nested loop complexity? Suggest an optimization approach.",
            "difficulty": "hard",
            "keywords": ["optimization", "reduce complexity", "hash table", "preprocessing"]
        }
    ],
    "HashMap / Dictionary": [
        {
            "question": "Why did you choose to use a dictionary/hashmap in your solution?",
            "difficulty": "medium",
            "keywords": ["O(1) lookup", "constant time", "key-value", "faster access"]
        }
    ],
    "Object-Oriented Programming (classes)": [
        {
            "question": "Explain the purpose of the classes you defined and their relationships.",
            "difficulty": "medium",
            "keywords": ["encapsulation", "abstraction", "inheritance", "class design"]
        }
    ],
    "Exception handling": [
        {
            "question": "What exceptions are you handling and why is it important?",
            "difficulty": "easy",
            "keywords": ["try-except", "error handling", "robustness", "edge cases"]
        }
    ],
    "Function decomposition": [
        {
            "question": "Explain how you broke down the problem into functions and why.",
            "difficulty": "medium",
            "keywords": ["modularity", "single responsibility", "reusability", "maintainability"],
            "question_type": "text"
        }
    ]
}

# Coding question templates - for testing actual code implementation
CODE_QUESTION_TEMPLATES = {
    "Sorting": [
        {
            "question": "Write a Python function called 'bubble_sort' that takes a list of integers and returns a sorted list using the bubble sort algorithm.",
            "difficulty": "easy",
            "keywords": ["sorting", "bubble sort", "swap", "iteration"],
            "question_type": "code",
            "function_name": "bubble_sort",
            "test_cases": [
                {"input": [[5, 2, 8, 1, 9]], "expected_output": [1, 2, 5, 8, 9]},
                {"input": [[3, 2, 1]], "expected_output": [1, 2, 3]},
                {"input": [[1]], "expected_output": [1]},
                {"input": [[]], "expected_output": []},
                {"input": [[4, 4, 4]], "expected_output": [4, 4, 4]}
            ],
            "max_marks": 2.0
        },
        {
            "question": "Write a Python function called 'merge_two_sorted' that takes two sorted lists and returns a single sorted merged list.",
            "difficulty": "medium",
            "keywords": ["merge", "sorted", "two pointers"],
            "question_type": "code",
            "function_name": "merge_two_sorted",
            "test_cases": [
                {"input": [[1, 3, 5], [2, 4, 6]], "expected_output": [1, 2, 3, 4, 5, 6]},
                {"input": [[], [1, 2, 3]], "expected_output": [1, 2, 3]},
                {"input": [[1, 2, 3], []], "expected_output": [1, 2, 3]},
                {"input": [[1, 5, 9], [2, 3, 4]], "expected_output": [1, 2, 3, 4, 5, 9]}
            ],
            "max_marks": 2.0
        }
    ],
    "Searching": [
        {
            "question": "Write a Python function called 'binary_search' that takes a sorted list and a target value, and returns the index of the target (or -1 if not found).",
            "difficulty": "easy",
            "keywords": ["binary search", "sorted", "divide and conquer"],
            "question_type": "code",
            "function_name": "binary_search",
            "test_cases": [
                {"input": [[1, 2, 3, 4, 5], 3], "expected_output": 2},
                {"input": [[1, 2, 3, 4, 5], 1], "expected_output": 0},
                {"input": [[1, 2, 3, 4, 5], 5], "expected_output": 4},
                {"input": [[1, 2, 3, 4, 5], 6], "expected_output": -1},
                {"input": [[], 1], "expected_output": -1}
            ],
            "max_marks": 2.0
        },
        {
            "question": "Write a Python function called 'linear_search' that takes a list and a target value, and returns the index of the first occurrence (or -1 if not found).",
            "difficulty": "easy",
            "keywords": ["linear search", "iteration", "find"],
            "question_type": "code",
            "function_name": "linear_search",
            "test_cases": [
                {"input": [[10, 20, 30, 40], 30], "expected_output": 2},
                {"input": [[5, 5, 5], 5], "expected_output": 0},
                {"input": [[1, 2, 3], 4], "expected_output": -1},
                {"input": [[], 1], "expected_output": -1}
            ],
            "max_marks": 2.0
        }
    ],
    "Recursion": [
        {
            "question": "Write a Python function called 'factorial' that calculates the factorial of a non-negative integer using recursion.",
            "difficulty": "easy",
            "keywords": ["recursion", "factorial", "base case"],
            "question_type": "code",
            "function_name": "factorial",
            "test_cases": [
                {"input": [5], "expected_output": 120},
                {"input": [0], "expected_output": 1},
                {"input": [1], "expected_output": 1},
                {"input": [4], "expected_output": 24}
            ],
            "max_marks": 2.0
        }
    ],
    "Dynamic Programming": [
        {
            "question": "Write a Python function called 'fibonacci' that returns the nth Fibonacci number using dynamic programming (memoization).",
            "difficulty": "medium",
            "keywords": ["fibonacci", "memoization", "dynamic programming"],
            "question_type": "code",
            "function_name": "fibonacci",
            "test_cases": [
                {"input": [0], "expected_output": 0},
                {"input": [1], "expected_output": 1},
                {"input": [5], "expected_output": 5},
                {"input": [10], "expected_output": 55}
            ],
            "max_marks": 2.0
        }
    ]
}

def generate_questions(
    patterns: List[DetectedPattern],
    algorithm: AlgorithmPrediction,
    quality: QualityScore
) -> List[InterviewQuestion]:
    """Generate 3-5 personalized interview questions (text + code) based on detected patterns"""
    
    questions = []
    question_id = 1
    
    # MANDATORY: Add at least 1-2 coding questions (priority)
    coding_questions_added = 0
    max_coding_questions = 2
    used_code_patterns = set()  # Track patterns used for coding questions
    
    # Try to add coding question from detected algorithm first
    if algorithm.label in CODE_QUESTION_TEMPLATES and coding_questions_added < max_coding_questions:
        code_questions = CODE_QUESTION_TEMPLATES[algorithm.label]
        selected = random.choice(code_questions)
        questions.append(InterviewQuestion(
            id=f"q{question_id}",
            pattern=algorithm.label,
            question=selected["question"],
            difficulty=selected["difficulty"],
            expected_keywords=selected["keywords"],
            max_marks=selected.get("max_marks", 2.0),
            question_type="code",
            function_name=selected.get("function_name"),
            test_cases=selected.get("test_cases")
        ))
        question_id += 1
        coding_questions_added += 1
        used_code_patterns.add(algorithm.label)
    
    # If no coding question added yet from algorithm, try from detected patterns
    if coding_questions_added == 0:
        for pattern in patterns:
            if pattern.present and pattern.name in CODE_QUESTION_TEMPLATES:
                code_questions = CODE_QUESTION_TEMPLATES[pattern.name]
                selected = random.choice(code_questions)
                questions.append(InterviewQuestion(
                    id=f"q{question_id}",
                    pattern=pattern.name,
                    question=selected["question"],
                    difficulty=selected["difficulty"],
                    expected_keywords=selected["keywords"],
                    max_marks=selected.get("max_marks", 2.0),
                    question_type="code",
                    function_name=selected.get("function_name"),
                    test_cases=selected.get("test_cases")
                ))
                question_id += 1
                coding_questions_added += 1
                used_code_patterns.add(pattern.name)
                break
    
    # FALLBACK: If still no coding question, add a random one from any available template
    if coding_questions_added == 0:
        all_code_templates = []
        for pattern_name, templates in CODE_QUESTION_TEMPLATES.items():
            for template in templates:
                all_code_templates.append((pattern_name, template))
        
        if all_code_templates:
            pattern_name, selected = random.choice(all_code_templates)
            questions.append(InterviewQuestion(
                id=f"q{question_id}",
                pattern=pattern_name,
                question=selected["question"],
                difficulty=selected["difficulty"],
                expected_keywords=selected["keywords"],
                max_marks=selected.get("max_marks", 2.0),
                question_type="code",
                function_name=selected.get("function_name"),
                test_cases=selected.get("test_cases")
            ))
            question_id += 1
            coding_questions_added += 1
            used_code_patterns.add(pattern_name)
    
    # Now add text question for the main algorithm
    if algorithm.label in QUESTION_TEMPLATES:
        algo_questions = QUESTION_TEMPLATES[algorithm.label]
        selected = random.choice(algo_questions)
        questions.append(InterviewQuestion(
            id=f"q{question_id}",
            pattern=algorithm.label,
            question=selected["question"],
            difficulty=selected["difficulty"],
            expected_keywords=selected["keywords"],
            max_marks=1.0,
            question_type="text"
        ))
        question_id += 1
    
    # Add text questions for other detected patterns
    for pattern in patterns:
        if pattern.present and pattern.name in QUESTION_TEMPLATES:
            if len(questions) >= 7:  # Max total questions
                break
            
            pattern_questions = QUESTION_TEMPLATES[pattern.name]
            selected = random.choice(pattern_questions)
            
            questions.append(InterviewQuestion(
                id=f"q{question_id}",
                pattern=pattern.name,
                question=selected["question"],
                difficulty=selected["difficulty"],
                expected_keywords=selected["keywords"],
                max_marks=1.0,
                question_type="text"
            ))
            question_id += 1
    
    # Add additional coding question from detected patterns if we have room
    if coding_questions_added < max_coding_questions:
        for pattern in patterns:
            if pattern.present and pattern.name in CODE_QUESTION_TEMPLATES:
                # Skip if we already used this pattern for a coding question
                if pattern.name in used_code_patterns:
                    continue
                if coding_questions_added >= max_coding_questions:
                    break
                code_questions = CODE_QUESTION_TEMPLATES[pattern.name]
                selected = random.choice(code_questions)
                questions.append(InterviewQuestion(
                    id=f"q{question_id}",
                    pattern=pattern.name,
                    question=selected["question"],
                    difficulty=selected["difficulty"],
                    expected_keywords=selected["keywords"],
                    max_marks=selected.get("max_marks", 2.0),
                    question_type="code",
                    function_name=selected.get("function_name"),
                    test_cases=selected.get("test_cases")
                ))
                question_id += 1
                coding_questions_added += 1
                used_code_patterns.add(pattern.name)
    
    # Ensure minimum 3 questions
    if len(questions) < 3:
        # Add general questions
        general = [
            {
                "pattern": "General",
                "question": "What is the overall time complexity of your solution?",
                "difficulty": "medium",
                "keywords": ["time complexity", "Big O", "analysis"],
                "question_type": "text"
            },
            {
                "pattern": "General",
                "question": "What test cases would you write to verify your implementation?",
                "difficulty": "easy",
                "keywords": ["test cases", "edge cases", "validation", "corner cases"],
                "question_type": "text"
            }
        ]
        
        for q in general:
            if len(questions) >= 3:
                break
            questions.append(InterviewQuestion(
                id=f"q{question_id}",
                pattern=q["pattern"],
                question=q["question"],
                difficulty=q["difficulty"],
                expected_keywords=q["keywords"],
                max_marks=1.0,
                question_type="text"
            ))
            question_id += 1
    
    return questions[:7]  # Max 7 questions (5 text + 2 code)
