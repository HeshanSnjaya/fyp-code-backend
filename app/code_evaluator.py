"""
Code evaluator for executing and testing student-submitted code
"""
import ast
import io
import sys
import traceback
from typing import Dict, List, Any, Tuple
from contextlib import redirect_stdout, redirect_stderr
import signal
from dataclasses import dataclass


@dataclass
class TestResult:
    """Result of executing a single test case"""
    passed: bool
    input_data: Any
    expected_output: Any
    actual_output: Any
    error: str = ""
    execution_time: float = 0.0


class TimeoutException(Exception):
    """Raised when code execution times out"""
    pass


def timeout_handler(signum, frame):
    """Signal handler for timeout"""
    raise TimeoutException("Code execution timed out")


class CodeEvaluator:
    """Safely evaluate Python code submissions"""
    
    def __init__(self, timeout_seconds: int = 5):
        self.timeout_seconds = timeout_seconds
        self.max_output_length = 10000  # Prevent excessive output
    
    def validate_code_syntax(self, code: str) -> Tuple[bool, str]:
        """Check if code has valid Python syntax"""
        try:
            ast.parse(code)
            return True, ""
        except SyntaxError as e:
            return False, f"Syntax Error at line {e.lineno}: {e.msg}"
        except Exception as e:
            return False, f"Invalid code: {str(e)}"
    
    def check_forbidden_imports(self, code: str) -> Tuple[bool, str]:
        """Check for potentially dangerous imports"""
        forbidden = ['os', 'sys', 'subprocess', 'eval', 'exec', '__import__']
        forbidden_found = []
        
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(f in alias.name for f in forbidden):
                            forbidden_found.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module and any(f in node.module for f in forbidden):
                        forbidden_found.append(node.module)
        except:
            pass
        
        if forbidden_found:
            return False, f"Forbidden imports detected: {', '.join(forbidden_found)}"
        return True, ""
    
    def extract_function(self, code: str, function_name: str) -> Tuple[bool, str, Any]:
        """Extract a specific function from the code"""
        try:
            # Create a clean namespace
            namespace = {}
            
            # Execute the code to define the function
            exec(code, namespace)
            
            # Check if the function exists
            if function_name not in namespace:
                return False, f"Function '{function_name}' not found in code", None
            
            func = namespace[function_name]
            
            # Verify it's callable
            if not callable(func):
                return False, f"'{function_name}' is not a function", None
            
            return True, "", func
            
        except Exception as e:
            return False, f"Error loading code: {str(e)}", None
    
    def run_test_case(
        self, 
        func: Any, 
        input_data: Any, 
        expected_output: Any,
        timeout: int = None
    ) -> TestResult:
        """Run a single test case"""
        import time
        
        if timeout is None:
            timeout = self.timeout_seconds
        
        start_time = time.time()
        
        try:
            # Capture stdout and stderr
            stdout_capture = io.StringIO()
            stderr_capture = io.StringIO()
            
            # Set timeout (Unix-like systems only)
            # For Windows, we'll skip signal-based timeout
            try:
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(timeout)
            except (AttributeError, ValueError):
                # Windows doesn't support SIGALRM
                pass
            
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                # Execute the function
                if isinstance(input_data, (list, tuple)):
                    actual_output = func(*input_data)
                elif isinstance(input_data, dict):
                    actual_output = func(**input_data)
                else:
                    actual_output = func(input_data)
            
            # Cancel timeout
            try:
                signal.alarm(0)
            except (AttributeError, ValueError):
                pass
            
            execution_time = time.time() - start_time
            
            # Check if output matches expected
            passed = self._compare_outputs(actual_output, expected_output)
            
            return TestResult(
                passed=passed,
                input_data=input_data,
                expected_output=expected_output,
                actual_output=actual_output,
                execution_time=execution_time
            )
            
        except TimeoutException:
            return TestResult(
                passed=False,
                input_data=input_data,
                expected_output=expected_output,
                actual_output=None,
                error=f"Execution timed out (>{timeout}s)"
            )
        except Exception as e:
            return TestResult(
                passed=False,
                input_data=input_data,
                expected_output=expected_output,
                actual_output=None,
                error=f"{type(e).__name__}: {str(e)}"
            )
    
    def _compare_outputs(self, actual: Any, expected: Any) -> bool:
        """Compare actual and expected outputs"""
        try:
            # Handle floating point comparisons
            if isinstance(actual, float) and isinstance(expected, float):
                return abs(actual - expected) < 1e-6
            
            # Handle lists of floats
            if isinstance(actual, list) and isinstance(expected, list):
                if len(actual) != len(expected):
                    return False
                for a, e in zip(actual, expected):
                    if isinstance(a, float) and isinstance(e, float):
                        if abs(a - e) >= 1e-6:
                            return False
                    elif a != e:
                        return False
                return True
            
            # Direct comparison
            return actual == expected
        except:
            return False
    
    def evaluate_code(
        self,
        code: str,
        test_cases: List[Dict[str, Any]],
        function_name: str
    ) -> Dict[str, Any]:
        """
        Evaluate submitted code against test cases
        
        Args:
            code: Student's Python code
            test_cases: List of dicts with 'input' and 'expected_output' keys
            function_name: Name of the function to test
        
        Returns:
            Dict with evaluation results
        """
        # Defensive parsing: handle test_cases as string or list
        if isinstance(test_cases, str):
            try:
                import json
                test_cases = json.loads(test_cases)
            except json.JSONDecodeError:
                return {
                    "valid_syntax": False,
                    "syntax_error": "Invalid test cases format",
                    "function_found": False,
                    "test_results": [],
                    "passed_count": 0,
                    "total_count": 0,
                    "pass_rate": 0.0,
                    "score": 0.0,
                    "feedback": "Error: Test cases are not in valid JSON format"
                }
        
        results = {
            "valid_syntax": False,
            "syntax_error": "",
            "function_found": False,
            "test_results": [],
            "passed_count": 0,
            "total_count": len(test_cases),
            "pass_rate": 0.0,
            "score": 0.0,
            "feedback": ""
        }
        
        # Check syntax
        valid, error = self.validate_code_syntax(code)
        if not valid:
            results["syntax_error"] = error
            results["feedback"] = f"Syntax Error: {error}"
            return results
        
        results["valid_syntax"] = True
        
        # Check forbidden imports
        safe, error = self.check_forbidden_imports(code)
        if not safe:
            results["syntax_error"] = error
            results["feedback"] = f"Security Error: {error}"
            return results
        
        # Extract function
        found, error, func = self.extract_function(code, function_name)
        if not found:
            results["syntax_error"] = error
            results["feedback"] = error
            return results
        
        results["function_found"] = True
        
        # Run test cases
        test_results = []
        passed_count = 0
        
        for i, test_case in enumerate(test_cases):
            input_data = test_case.get("input")
            expected_output = test_case.get("expected_output")
            
            test_result = self.run_test_case(func, input_data, expected_output)
            test_results.append({
                "test_number": i + 1,
                "passed": test_result.passed,
                "input": str(input_data),
                "expected": str(expected_output),
                "actual": str(test_result.actual_output),
                "error": test_result.error,
                "execution_time": round(test_result.execution_time, 4)
            })
            
            if test_result.passed:
                passed_count += 1
        
        results["test_results"] = test_results
        results["passed_count"] = passed_count
        results["pass_rate"] = passed_count / len(test_cases) if test_cases else 0
        
        # Calculate score (0-1 scale)
        results["score"] = results["pass_rate"]
        
        # Generate feedback
        if passed_count == len(test_cases):
            results["feedback"] = f"Perfect! All {len(test_cases)} test cases passed."
        elif passed_count > 0:
            results["feedback"] = f"Partial: {passed_count}/{len(test_cases)} test cases passed."
        else:
            results["feedback"] = "No test cases passed. Review your implementation."
        
        return results


# Global evaluator instance
code_evaluator = CodeEvaluator(timeout_seconds=5)
