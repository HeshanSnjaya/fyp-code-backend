#!/usr/bin/env python3
"""
Database initialization script with default admin user and question bank
Run this script once to populate the database
"""

from app.database import SessionLocal, init_db
from app.models import User, Question, UserRole, DifficultyLevel, QuestionType
from app.auth import get_password_hash
import json

def seed_database():
    print("🌱 Seeding database...")
    
    db = SessionLocal()
    
    try:
        # Create default admin user
        admin = db.query(User).filter(User.username == "admin").first()
        if not admin:
            admin = User(
                email="admin@codeeval.com",
                username="admin",
                hashed_password=get_password_hash("admin123"),
                role=UserRole.ADMIN,
                is_active=True
            )
            db.add(admin)
            print("✓ Created admin user (username: admin, password: admin123)")
        else:
            print("ℹ Admin user already exists")
        
        # Check if questions already exist
        existing_count = db.query(Question).count()
        if existing_count > 0:
            print(f"ℹ {existing_count} questions already exist, skipping question seed")
            db.commit()
            return
        
        # Sorting Questions
        sorting_questions = [
            Question(
                pattern="Sorting",
                question_text="Explain the time complexity of your sorting algorithm. Why did you choose this approach?",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.TEXT,
                expected_keywords=["O(n log n)", "time complexity", "comparison", "divide and conquer"],
                max_marks=10
            ),
            Question(
                pattern="Sorting",
                question_text="What is the space complexity of your sorting implementation? Can it be optimized further?",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.TEXT,
                expected_keywords=["space complexity", "O(n)", "O(1)", "in-place", "auxiliary space"],
                max_marks=10
            ),
            Question(
                pattern="Sorting",
                question_text="How does your algorithm handle already sorted or reverse sorted arrays? Describe best and worst-case scenarios.",
                difficulty=DifficultyLevel.HARD,
                question_type=QuestionType.TEXT,
                expected_keywords=["best case", "worst case", "sorted", "reverse", "O(n)", "O(n^2)"],
                max_marks=15
            ),
        ]
        
        # Searching Questions
        searching_questions = [
            Question(
                pattern="Searching",
                question_text="What are the prerequisites for your search algorithm to work correctly?",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.TEXT,
                expected_keywords=["sorted array", "prerequisites", "condition", "binary search", "ordered"],
                max_marks=10
            ),
            Question(
                pattern="Searching",
                question_text="What is the time complexity of your search algorithm? Justify your answer.",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.TEXT,
                expected_keywords=["O(log n)", "logarithmic", "time complexity", "binary", "linear"],
                max_marks=10
            ),
            Question(
                pattern="Searching",
                question_text="How would you modify your search algorithm to find the first or last occurrence of a target?",
                difficulty=DifficultyLevel.HARD,
                question_type=QuestionType.TEXT,
                expected_keywords=["first occurrence", "last occurrence", "boundary", "lower bound", "upper bound"],
                max_marks=15
            ),
        ]
        
        # Recursion Questions
        recursion_questions = [
            Question(
                pattern="Recursion",
                question_text="Identify the base case(s) in your recursive function. Why are they necessary?",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.TEXT,
                expected_keywords=["base case", "termination", "recursion", "stop condition"],
                max_marks=10
            ),
            Question(
                pattern="Recursion",
                question_text="What is the recursive relation in your solution? How does the problem size reduce with each call?",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.TEXT,
                expected_keywords=["recurrence", "relation", "subproblem", "reduce", "smaller"],
                max_marks=10
            ),
            Question(
                pattern="Recursion",
                question_text="Analyze the space complexity considering the call stack. Can you convert this to an iterative solution?",
                difficulty=DifficultyLevel.HARD,
                question_type=QuestionType.TEXT,
                expected_keywords=["call stack", "stack space", "O(n)", "iterative", "convert", "depth"],
                max_marks=15
            ),
        ]
        
        # Dynamic Programming Questions
        dp_questions = [
            Question(
                pattern="Dynamic Programming",
                question_text="What are the overlapping subproblems in your DP solution?",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.TEXT,
                expected_keywords=["overlapping", "subproblems", "repeated", "memoization"],
                max_marks=10
            ),
            Question(
                pattern="Dynamic Programming",
                question_text="Explain the state definition and transition in your DP approach.",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.TEXT,
                expected_keywords=["state", "transition", "dp", "recurrence", "optimal substructure"],
                max_marks=10
            ),
            Question(
                pattern="Dynamic Programming",
                question_text="Can you optimize the space complexity of your DP solution? Describe the trade-offs.",
                difficulty=DifficultyLevel.HARD,
                question_type=QuestionType.TEXT,
                expected_keywords=["space optimization", "rolling array", "1D array", "trade-off", "memory"],
                max_marks=15
            ),
        ]
        
        # Greedy Algorithms Questions
        greedy_questions = [
            Question(
                pattern="Greedy Algorithms",
                question_text="What is the greedy choice property in your solution? Why does it lead to an optimal solution?",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.TEXT,
                expected_keywords=["greedy choice", "optimal", "local", "global"],
                max_marks=10
            ),
            Question(
                pattern="Greedy Algorithms",
                question_text="How do you prove that your greedy algorithm is correct?",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.TEXT,
                expected_keywords=["correctness", "proof", "exchange argument", "optimal", "greedy stays ahead"],
                max_marks=10
            ),
            Question(
                pattern="Greedy Algorithms",
                question_text="Compare your greedy approach with a dynamic programming solution for this problem.",
                difficulty=DifficultyLevel.HARD,
                question_type=QuestionType.TEXT,
                expected_keywords=["greedy", "dynamic programming", "comparison", "time complexity", "optimal"],
                max_marks=15
            ),
        ]
        
        # Graph Algorithms Questions
        graph_questions = [
            Question(
                pattern="Graph Algorithms",
                question_text="What graph representation did you use (adjacency list/matrix)? Why?",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.TEXT,
                expected_keywords=["adjacency list", "adjacency matrix", "graph", "representation"],
                max_marks=10
            ),
            Question(
                pattern="Graph Algorithms",
                question_text="What is the time and space complexity of your graph traversal? How does it scale with vertices and edges?",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.TEXT,
                expected_keywords=["O(V+E)", "vertices", "edges", "BFS", "DFS", "complexity"],
                max_marks=10
            ),
            Question(
                pattern="Graph Algorithms",
                question_text="How does your algorithm handle disconnected components or cycles in the graph?",
                difficulty=DifficultyLevel.HARD,
                question_type=QuestionType.TEXT,
                expected_keywords=["disconnected", "cycles", "connected components", "visited", "detection"],
                max_marks=15
            ),
        ]
        
        # Tree Algorithms Questions
        tree_questions = [
            Question(
                pattern="Tree Algorithms",
                question_text="What tree traversal method does your solution use? Explain your choice.",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.TEXT,
                expected_keywords=["inorder", "preorder", "postorder", "traversal", "tree"],
                max_marks=10
            ),
            Question(
                pattern="Tree Algorithms",
                question_text="What is the height balance property in your tree? How do you maintain it?",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.TEXT,
                expected_keywords=["balance", "height", "AVL", "rotation", "balanced"],
                max_marks=10
            ),
        ]
        
        # String Algorithms Questions
        string_questions = [
            Question(
                pattern="String Algorithms",
                question_text="What pattern matching algorithm did you implement? Explain its efficiency.",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.TEXT,
                expected_keywords=["pattern matching", "KMP", "Boyer-Moore", "string", "efficiency"],
                max_marks=10
            ),
            Question(
                pattern="String Algorithms",
                question_text="How does your string algorithm handle edge cases like empty strings or special characters?",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.TEXT,
                expected_keywords=["edge cases", "empty string", "null", "special characters"],
                max_marks=10
            ),
        ]
        
        # Backtracking Questions
        backtracking_questions = [
            Question(
                pattern="Backtracking",
                question_text="Explain the backtracking strategy in your solution. When do you backtrack?",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.TEXT,
                expected_keywords=["backtrack", "constraint", "choice", "undo", "recursive"],
                max_marks=10
            ),
            Question(
                pattern="Backtracking",
                question_text="How can you optimize your backtracking solution with pruning?",
                difficulty=DifficultyLevel.HARD,
                question_type=QuestionType.TEXT,
                expected_keywords=["pruning", "optimization", "branch and bound", "early termination"],
                max_marks=15
            ),
        ]
        
        # ========== CODING QUESTIONS ==========
        
        # Sorting Coding Questions
        sorting_code_questions = [
            Question(
                pattern="Sorting",
                question_text="Write a Python function called 'bubble_sort' that takes a list of integers and returns a sorted list using the bubble sort algorithm.",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.CODE,
                expected_keywords=["bubble_sort"],
                test_cases=[
                    {"input": [[5, 2, 8, 1, 9]], "expected_output": [1, 2, 5, 8, 9]},
                    {"input": [[3, 2, 1]], "expected_output": [1, 2, 3]},
                    {"input": [[1]], "expected_output": [1]},
                    {"input": [[]], "expected_output": []},
                    {"input": [[4, 4, 4]], "expected_output": [4, 4, 4]}
                ],
                max_marks=20
            ),
            Question(
                pattern="Sorting",
                question_text="Write a Python function called 'merge_two_sorted' that takes two sorted lists and returns a single sorted merged list.",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.CODE,
                expected_keywords=["merge_two_sorted"],
                test_cases=[
                    {"input": [[1, 3, 5], [2, 4, 6]], "expected_output": [1, 2, 3, 4, 5, 6]},
                    {"input": [[], [1, 2, 3]], "expected_output": [1, 2, 3]},
                    {"input": [[1, 2, 3], []], "expected_output": [1, 2, 3]},
                    {"input": [[1, 5, 9], [2, 3, 4]], "expected_output": [1, 2, 3, 4, 5, 9]}
                ],
                max_marks=20
            ),
        ]
        
        # Searching Coding Questions
        searching_code_questions = [
            Question(
                pattern="Searching",
                question_text="Write a Python function called 'binary_search' that takes a sorted list and a target value, and returns the index of the target (or -1 if not found).",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.CODE,
                expected_keywords=["binary_search"],
                test_cases=[
                    {"input": [[1, 2, 3, 4, 5], 3], "expected_output": 2},
                    {"input": [[1, 2, 3, 4, 5], 1], "expected_output": 0},
                    {"input": [[1, 2, 3, 4, 5], 5], "expected_output": 4},
                    {"input": [[1, 2, 3, 4, 5], 6], "expected_output": -1},
                    {"input": [[], 1], "expected_output": -1}
                ],
                max_marks=20
            ),
            Question(
                pattern="Searching",
                question_text="Write a Python function called 'linear_search' that takes a list and a target value, and returns the index of the first occurrence (or -1 if not found).",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.CODE,
                expected_keywords=["linear_search"],
                test_cases=[
                    {"input": [[10, 20, 30, 40], 30], "expected_output": 2},
                    {"input": [[5, 5, 5], 5], "expected_output": 0},
                    {"input": [[1, 2, 3], 4], "expected_output": -1},
                    {"input": [[], 1], "expected_output": -1}
                ],
                max_marks=20
            ),
        ]
        
        # Recursion Coding Questions
        recursion_code_questions = [
            Question(
                pattern="Recursion",
                question_text="Write a Python function called 'factorial' that calculates the factorial of a non-negative integer using recursion.",
                difficulty=DifficultyLevel.EASY,
                question_type=QuestionType.CODE,
                expected_keywords=["factorial"],
                test_cases=[
                    {"input": [5], "expected_output": 120},
                    {"input": [0], "expected_output": 1},
                    {"input": [1], "expected_output": 1},
                    {"input": [4], "expected_output": 24}
                ],
                max_marks=20
            ),
        ]
        
        # Dynamic Programming Coding Questions
        dp_code_questions = [
            Question(
                pattern="Dynamic Programming",
                question_text="Write a Python function called 'fibonacci' that returns the nth Fibonacci number (0-indexed).",
                difficulty=DifficultyLevel.MEDIUM,
                question_type=QuestionType.CODE,
                expected_keywords=["fibonacci"],
                test_cases=[
                    {"input": [0], "expected_output": 0},
                    {"input": [1], "expected_output": 1},
                    {"input": [5], "expected_output": 5},
                    {"input": [10], "expected_output": 55},
                    {"input": [7], "expected_output": 13}
                ],
                max_marks=20
            ),
        ]
        
        # Combine all questions
        all_questions = (
            sorting_questions + searching_questions + recursion_questions + 
            dp_questions + greedy_questions + graph_questions + 
            tree_questions + string_questions + backtracking_questions +
            sorting_code_questions + searching_code_questions + 
            recursion_code_questions + dp_code_questions
        )

        
        # Add all questions to database
        for question in all_questions:
            db.add(question)
        
        db.commit()
        print(f"✓ Created {len(all_questions)} questions across {len(set(q.pattern for q in all_questions))} patterns")
        
        # Print summary
        patterns_count = {}
        for q in all_questions:
            patterns_count[q.pattern] = patterns_count.get(q.pattern, 0) + 1
        
        print("\n📊 Question distribution:")
        for pattern, count in sorted(patterns_count.items()):
            print(f"   - {pattern}: {count} questions")
        
        print("\n🎯 Database seeding completed successfully!")
        print("\n📝 Login credentials:")
        print("   Admin - username: admin, password: admin123")
        
    except Exception as e:
        print(f"❌ Error seeding database: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    print("Initializing database schema...")
    init_db()
    print("✓ Schema created\n")
    seed_database()
