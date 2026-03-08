import torch
import pickle
import os
from transformers import AutoTokenizer, AutoModel
import numpy as np
from typing import Tuple
from .settings import settings

class AlgorithmClassifier:
    """CodeBERT + RandomForest algorithm classifier"""
    
    def __init__(self):
        self.tokenizer = None
        self.codebert_model = None
        self.rf_classifier = None
        self.label_map = None
        self.loaded = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def load_model(self):
        """Load CodeBERT and trained Random Forest model"""
        if self.loaded:
            return
            
        try:
            model_dir = settings.codebert_model_path
            
            # Load CodeBERT
            if os.path.exists(os.path.join(model_dir, 'codebert')):
                self.tokenizer = AutoTokenizer.from_pretrained(
                    os.path.join(model_dir, 'codebert')
                )
                self.codebert_model = AutoModel.from_pretrained(
                    os.path.join(model_dir, 'codebert')
                )
            else:
                # Fallback to HuggingFace
                print("⚠ Loading CodeBERT from HuggingFace (first time may be slow)")
                self.tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
                self.codebert_model = AutoModel.from_pretrained("microsoft/codebert-base")
            
            self.codebert_model.to(self.device)
            self.codebert_model.eval()
            
            # Load Random Forest classifier
            rf_path = os.path.join(model_dir, 'algorithm_classifier.pkl')
            if os.path.exists(rf_path):
                with open(rf_path, 'rb') as f:
                    self.rf_classifier = pickle.load(f)
            else:
                print("⚠ Random Forest model not found, using fallback")
                self.rf_classifier = None
            
            # Load label map
            label_map_path = os.path.join(model_dir, 'label_map.pkl')
            if os.path.exists(label_map_path):
                with open(label_map_path, 'rb') as f:
                    self.label_map = pickle.load(f)
            else:
                # Default labels for your 12 patterns
                self.label_map = {
                    0: "Sorting",
                    1: "Searching",
                    2: "Recursion",
                    3: "Dynamic Programming",
                    4: "Greedy Algorithms"
                }
            
            self.loaded = True
            print("✓ CodeBERT + RandomForest model loaded successfully")
            print(f"  Device: {self.device}")
            print(f"  Labels: {list(self.label_map.values())}")
            
        except Exception as e:
            print(f"⚠ Could not load models: {e}")
            print("  Using fallback heuristic classifier")
    
    def get_code_embedding(self, code: str) -> np.ndarray:
        """Convert code to CodeBERT embedding"""
        inputs = self.tokenizer(
            code,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.codebert_model(**inputs)
            # Use [CLS] token embedding
            embedding = outputs.last_hidden_state[:, 0, :].squeeze()
            return embedding.cpu().numpy()
    
    def predict(self, code: str) -> Tuple[str, float]:
        """Hybrid prediction: combines ML classifier with keyword analysis"""
        if not self.loaded or self.rf_classifier is None:
            return self._keyword_predict(code)
        
        try:
            # Get ML prediction
            embedding = self.get_code_embedding(code)
            pred_label = self.rf_classifier.predict([embedding])[0]
            ml_confidence = float(np.max(self.rf_classifier.predict_proba([embedding])))
            ml_label = self.label_map.get(pred_label, "Unknown Algorithm")
            
            # Get keyword-based prediction
            keyword_label, keyword_confidence = self._keyword_predict(code)
            
            # Hybrid decision logic
            return self._combine_predictions(
                ml_label, ml_confidence,
                keyword_label, keyword_confidence,
                code
            )
            
        except Exception as e:
            print(f"ML Prediction error: {e}, using keyword-based prediction")
            return self._keyword_predict(code)
    
    def _combine_predictions(
        self, 
        ml_label: str, 
        ml_confidence: float,
        keyword_label: str, 
        keyword_confidence: float,
        code: str
    ) -> Tuple[str, float]:
        """Combine ML and keyword predictions intelligently"""
        
        # Normalize labels for comparison (handle variations)
        ml_normalized = ml_label.lower().replace(" ", "_").replace("-", "_")
        kw_normalized = keyword_label.lower().replace(" ", "_").replace("-", "_")
        
        # If both predictions agree, boost confidence
        if ml_normalized == kw_normalized or ml_label in keyword_label or keyword_label in ml_label:
            combined_confidence = min(0.95, (ml_confidence + keyword_confidence) / 2 + 0.15)
            print(f"✓ Hybrid match: {keyword_label} (ML: {ml_confidence:.2f}, KW: {keyword_confidence:.2f} → {combined_confidence:.2f})")
            return keyword_label, combined_confidence
        
        # If keyword has very high confidence, trust it (specific patterns found)
        if keyword_confidence >= 0.75:
            print(f"✓ High-confidence keyword: {keyword_label} ({keyword_confidence:.2f}) over ML: {ml_label} ({ml_confidence:.2f})")
            return keyword_label, keyword_confidence
        
        # If ML has high confidence and keyword is low (general), trust ML
        if ml_confidence >= 0.80 and keyword_confidence < 0.50:
            print(f"✓ High-confidence ML: {ml_label} ({ml_confidence:.2f}) over keyword: {keyword_label} ({keyword_confidence:.2f})")
            return ml_label, ml_confidence
        
        # If keyword found specific algorithm pattern, prefer it
        if keyword_label not in ["General Algorithm", "Recursion"] and keyword_confidence >= 0.60:
            print(f"✓ Specific keyword pattern: {keyword_label} ({keyword_confidence:.2f})")
            return keyword_label, keyword_confidence
        
        # Default: use the prediction with higher confidence
        if keyword_confidence > ml_confidence:
            print(f"✓ Using keyword prediction: {keyword_label} ({keyword_confidence:.2f})")
            return keyword_label, keyword_confidence
        else:
            print(f"✓ Using ML prediction: {ml_label} ({ml_confidence:.2f})")
            return ml_label, ml_confidence
    
    def _keyword_predict(self, code: str) -> Tuple[str, float]:
        """Enhanced keyword-based fallback with better detection"""
        code_lower = code.lower()
        
        # Sorting algorithms - check for specific patterns
        sorting_keywords = ["merge_sort", "mergesort", "merge(", "quicksort", "quick_sort", 
                           "bubblesort", "bubble_sort", "heapsort", "insertionsort", 
                           "selectionsort", ".sort(", "sorted("]
        if any(word in code_lower for word in sorting_keywords):
            if "merge" in code_lower:
                return "merge_sort", 0.75
            elif "quick" in code_lower:
                return "quick_sort", 0.75
            elif "bubble" in code_lower:
                return "bubble_sort", 0.75
            else:
                return "Sorting", 0.70
        
        # Searching algorithms
        if ("binary" in code_lower and "search" in code_lower) or "binary_search" in code_lower:
            return "binary_search", 0.75
        elif "linear" in code_lower and "search" in code_lower:
            return "linear_search", 0.70
        elif "search" in code_lower:
            return "Searching", 0.65
        
        # Graph algorithms
        if any(word in code_lower for word in ["bfs", "breadth", "queue"]):
            return "bfs", 0.70
        elif any(word in code_lower for word in ["dfs", "depth", "stack"]):
            return "dfs", 0.70
        elif any(word in code_lower for word in ["graph", "dijkstra", "adjacency"]):
            return "Graph Algorithms", 0.65
        
        # Recursion - check for recursive function calls
        if code.count("def ") > 0:
            funcs = []
            for line in code.split("\n"):
                if "def " in line and "(" in line:
                    func_name = line.split("def ")[1].split("(")[0].strip()
                    funcs.append(func_name)
            
            # Check if any function calls itself
            for func in funcs:
                func_body = code.split(f"def {func}")[1] if f"def {func}" in code else ""
                if func in func_body:
                    return "Recursion", 0.80
        
        # Dynamic Programming
        if any(word in code_lower for word in ["dp[", "memo[", "cache", "dynamic", "tabulation"]):
            return "Dynamic Programming", 0.70
        elif "fibonacci" in code_lower or "knapsack" in code_lower:
            return "Dynamic Programming", 0.65
        
        # Greedy Algorithms
        if any(word in code_lower for word in ["greedy", "interval", "activity"]):
            return "Greedy Algorithms", 0.65
        elif code_lower.count("min(") > 2 or code_lower.count("max(") > 2:
            return "Greedy Algorithms", 0.50
        
        # Tree algorithms
        if any(word in code_lower for word in ["tree", "binary tree", "bst", "treenode"]):
            return "Tree Algorithms", 0.60
        
        # Backtracking
        if any(word in code_lower for word in ["backtrack", "permutation", "combination"]):
            return "Backtracking", 0.65
        
        return "General Algorithm", 0.45

# Global classifier instance
classifier = AlgorithmClassifier()
