"""
FastAPI system for word selection with CSV-based allowed combinations
Loads ~40,000 allowed combinations from CSV instead of using restrictions
This is more efficient than defining forbidden combinations
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Set, Optional
import csv
import random
import os
from collections import defaultdict
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Word Selection API",
    description="Progressive 3-step word selection with CSV-based allowed combinations",
    version="2.0.0"
)

# ============================================================================
# DATA STRUCTURES
# ============================================================================

class WordCombinations:
    """Manages word lists and allowed combinations from CSV"""
    
    def __init__(self, csv_filepath: str = "combinations.csv"):
        self.csv_filepath = csv_filepath
        
        # Store unique words per list
        self.list1 = set()  # Subject (Column 1)
        self.list2 = set()  # Verb (Column 2)
        self.list3 = set()  # Object (Column 3)
        
        # Store allowed combinations
        # Format: (word1, word2) -> Set of allowed word3s
        self.allowed_combinations: Dict[tuple, Set[str]] = defaultdict(set)
        
        # For reverse lookup - what word1s can be paired with word2
        # Format: word1 -> Set of possible word2s
        self.word1_to_word2: Dict[str, Set[str]] = defaultdict(set)
        
        # For reverse lookup - what combinations exist for word1
        # Format: word1 -> List of (word2, word3) tuples
        self.word1_combinations: Dict[str, List[tuple]] = defaultdict(list)
        
        # Load combinations from CSV
        self.load_from_csv()
    
    def load_from_csv(self):
        """Load allowed combinations from CSV file"""
        if not os.path.exists(self.csv_filepath):
            logger.warning(f"CSV file {self.csv_filepath} not found. Using empty dataset.")
            return
        
        try:
            with open(self.csv_filepath, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                
                # Handle both "Subject,Verb,Object" and other header names
                rows = list(reader)
                if not rows:
                    logger.warning("CSV file is empty")
                    return
                
                # Determine column names
                fieldnames = reader.fieldnames or list(rows[0].keys())
                col1, col2, col3 = fieldnames[0], fieldnames[1], fieldnames[2]
                
                logger.info(f"Loading combinations with columns: {col1}, {col2}, {col3}")
                
                for row in rows:
                    word1 = row[col1].strip() if col1 in row else ""
                    word2 = row[col2].strip() if col2 in row else ""
                    word3 = row[col3].strip() if col3 in row else ""
                    
                    if not (word1 and word2 and word3):
                        continue  # Skip incomplete rows
                    
                    # Add to word lists
                    self.list1.add(word1)
                    self.list2.add(word2)
                    self.list3.add(word3)
                    
                    # Store allowed combination
                    self.allowed_combinations[(word1, word2)].add(word3)
                    self.word1_to_word2[word1].add(word2)
                    self.word1_combinations[word1].append((word2, word3))
            
            # Convert sets to sorted lists for consistency
            self.list1 = sorted(list(self.list1))
            self.list2 = sorted(list(self.list2))
            self.list3 = sorted(list(self.list3))
            
            logger.info(f"Loaded {len(self.list1)} unique subjects")
            logger.info(f"Loaded {len(self.list2)} unique verbs")
            logger.info(f"Loaded {len(self.list3)} unique objects")
            logger.info(f"Loaded {len(self.allowed_combinations)} allowed (subject, verb) pairs")
            
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise
    
    def get_available_list2_words(self, word1: str) -> List[str]:
        """
        Get available words from list2 (verbs) for a given word1 (subject)
        Returns all verbs that exist with this subject in the CSV
        """
        if word1 not in self.list1:
            raise ValueError(f"Word '{word1}' not found in list1 (subjects)")
        
        # Return all verbs that can be paired with this subject
        available = self.word1_to_word2.get(word1, set())
        return sorted(list(available))
    
    def get_available_list3_words(self, word1: str, word2: str) -> List[str]:
        """
        Get available words from list3 (objects) for given word1 and word2
        Returns only objects that exist with this (subject, verb) pair in the CSV
        """
        if word1 not in self.list1:
            raise ValueError(f"Word '{word1}' not found in list1 (subjects)")
        if word2 not in self.list2:
            raise ValueError(f"Word '{word2}' not found in list2 (verbs)")
        
        # Return objects that are allowed with this combination
        available = self.allowed_combinations.get((word1, word2), set())
        return sorted(list(available))
    
    def is_valid_combination(self, word1: str, word2: str, word3: str) -> bool:
        """Check if a combination is allowed in the CSV"""
        if word1 not in self.list1:
            return False
        if word2 not in self.list2:
            return False
        if word3 not in self.list3:
            return False
        
        # Check if this exact combination exists in allowed_combinations
        return word3 in self.allowed_combinations.get((word1, word2), set())
    
    def get_stats(self) -> Dict:
        """Get statistics about loaded data"""
        total_combinations = sum(len(objects) for objects in self.allowed_combinations.values())
        
        return {
            "total_subjects": len(self.list1),
            "total_verbs": len(self.list2),
            "total_objects": len(self.list3),
            "total_allowed_combinations": total_combinations,
            "unique_subject_verb_pairs": len(self.allowed_combinations),
        }


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class Step1Request(BaseModel):
    word1: str
    
    class Config:
        example = {"word1": "People"}


class Step1Response(BaseModel):
    word1: str
    list2_words: List[str]
    count: int
    total_available: int
    
    class Config:
        example = {
            "word1": "People",
            "list2_words": ["Sitting", "Running", "Walking"],
            "count": 3,
            "total_available": 3
        }


class Step2Request(BaseModel):
    word1: str
    word2: str
    
    class Config:
        example = {"word1": "People", "word2": "Sitting"}


class Step2Response(BaseModel):
    word1: str
    word2: str
    list3_words: List[str]
    count: int
    total_available: int
    
    class Config:
        example = {
            "word1": "People",
            "word2": "Sitting",
            "list3_words": ["Zoo", "Cows", "Camera", "Kitchen"],
            "count": 4,
            "total_available": 4
        }


class FinalSelectionRequest(BaseModel):
    word1: str
    word2: str
    word3: str
    
    class Config:
        example = {
            "word1": "People",
            "word2": "Sitting",
            "word3": "Zoo"
        }


class FinalSelectionResponse(BaseModel):
    selection: List[str]
    is_valid: bool
    message: str
    
    class Config:
        example = {
            "selection": ["People", "Sitting", "Zoo"],
            "is_valid": True,
            "message": "Valid combination found in CSV!"
        }


class ValidationResponse(BaseModel):
    valid: bool
    message: str
    selection: Optional[List[str]] = None


# ============================================================================
# INITIALIZE WORD COMBINATIONS FROM CSV
# ============================================================================

# Try to load from CSV, fallback to example if not found
try:
    word_combinations = WordCombinations("combinations.csv")
except Exception as e:
    logger.error(f"Failed to load CSV: {e}")
    logger.info("Please ensure combinations.csv is in the same directory")
    word_combinations = None


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", tags=["Info"])
def root():
    """Welcome endpoint with API documentation"""
    if not word_combinations or not word_combinations.list1:
        return {
            "name": "Word Selection API",
            "description": "Progressive word selection based on CSV allowed combinations",
            "status": "NO CSV LOADED",
            "message": "Please ensure combinations.csv exists in the same directory",
            "csv_format": "Subject,Verb,Object",
            "example_rows": [
                "People,Sitting,Zoo",
                "People,Sitting,Cows",
                "People,Sitting,Camera"
            ]
        }
    
    stats = word_combinations.get_stats()
    return {
        "name": "Word Selection API",
        "description": "Progressive 3-step word selection based on CSV",
        "status": "CSV LOADED",
        "steps": {
            "1": "POST /step1 - Choose word from column 1 (Subject), receive random words from column 2 (Verb)",
            "2": "POST /step2 - Choose word from column 2 (Verb), receive random words from column 3 (Object)",
            "3": "POST /finalize - Submit all 3 words for validation"
        },
        "statistics": stats
    }


@app.get("/health", tags=["Info"])
def health_check():
    """Health check endpoint"""
    if not word_combinations or not word_combinations.list1:
        return {
            "status": "error",
            "message": "CSV not loaded"
        }
    
    stats = word_combinations.get_stats()
    return {
        "status": "healthy",
        **stats
    }


@app.get("/stats", tags=["Info"])
def get_statistics():
    """Get statistics about loaded data"""
    if not word_combinations or not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    return word_combinations.get_stats()


@app.get("/list1", tags=["Data"])
def get_list1():
    """Get all words from column 1 (Subject)"""
    if not word_combinations or not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    return {
        "count": len(word_combinations.list1),
        "words": word_combinations.list1
    }


@app.get("/list2", tags=["Data"])
def get_list2():
    """Get all words from column 2 (Verb)"""
    if not word_combinations or not word_combinations.list2:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    return {
        "count": len(word_combinations.list2),
        "words": word_combinations.list2
    }


@app.get("/list3", tags=["Data"])
def get_list3():
    """Get all words from column 3 (Object)"""
    if not word_combinations or not word_combinations.list3:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    return {
        "count": len(word_combinations.list3),
        "words": word_combinations.list3
    }


@app.post("/step1", response_model=Step1Response, tags=["Selection"])
def step1(request: Step1Request):
    """
    Step 1: User selects word from column 1 (Subject).
    Returns up to 8 random words from column 2 (Verb) that exist with this subject.
    """
    if not word_combinations or not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    try:
        available_words = word_combinations.get_available_list2_words(request.word1)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    if not available_words:
        raise HTTPException(
            status_code=400,
            detail=f"No verbs available for subject '{request.word1}'"
        )
    
    # Randomly select up to 8 words from available list
    num_words = min(8, len(available_words))
    selected_words = random.sample(available_words, num_words)
    
    return Step1Response(
        word1=request.word1,
        list2_words=sorted(selected_words),
        count=len(selected_words),
        total_available=len(available_words)
    )


@app.post("/step2", response_model=Step2Response, tags=["Selection"])
def step2(request: Step2Request):
    """
    Step 2: User selects word from column 2 (Verb).
    Returns up to 8 random words from column 3 (Object) for this (Subject, Verb) pair.
    """
    if not word_combinations or not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    try:
        available_words = word_combinations.get_available_list3_words(request.word1, request.word2)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    if not available_words:
        raise HTTPException(
            status_code=400,
            detail=f"No objects available for combination: {request.word1}, {request.word2}"
        )
    
    # Randomly select up to 8 words from available list
    num_words = min(8, len(available_words))
    selected_words = random.sample(available_words, num_words)
    
    return Step2Response(
        word1=request.word1,
        word2=request.word2,
        list3_words=sorted(selected_words),
        count=len(selected_words),
        total_available=len(available_words)
    )


@app.post("/finalize", response_model=FinalSelectionResponse, tags=["Selection"])
def finalize_selection(request: FinalSelectionRequest):
    """
    Step 3: User submits all 3 words.
    Validates that the combination exists in the CSV.
    """
    if not word_combinations or not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    # Check if combination is valid
    if not word_combinations.is_valid_combination(request.word1, request.word2, request.word3):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid combination: ({request.word1}, {request.word2}, {request.word3}) not found in CSV"
        )
    
    return FinalSelectionResponse(
        selection=[request.word1, request.word2, request.word3],
        is_valid=True,
        message="Valid combination found in CSV!"
    )


@app.post("/validate-combination", response_model=ValidationResponse, tags=["Validation"])
def validate_combination(request: FinalSelectionRequest):
    """
    Pre-validate a combination before final submission.
    Returns validation result without throwing errors.
    """
    if not word_combinations or not word_combinations.list1:
        return ValidationResponse(
            valid=False,
            message="CSV not loaded"
        )
    
    # Validate all words exist
    if request.word1 not in word_combinations.list1:
        return ValidationResponse(
            valid=False,
            message=f"'{request.word1}' not found in subjects"
        )
    
    if request.word2 not in word_combinations.list2:
        return ValidationResponse(
            valid=False,
            message=f"'{request.word2}' not found in verbs"
        )
    
    if request.word3 not in word_combinations.list3:
        return ValidationResponse(
            valid=False,
            message=f"'{request.word3}' not found in objects"
        )
    
    # Check if combination exists in CSV
    if not word_combinations.is_valid_combination(request.word1, request.word2, request.word3):
        return ValidationResponse(
            valid=False,
            message=f"Combination not allowed: ({request.word1}, {request.word2}, {request.word3})"
        )
    
    return ValidationResponse(
        valid=True,
        message="Valid combination!",
        selection=[request.word1, request.word2, request.word3]
    )


@app.get("/available-words/{word1}", tags=["Data"])
def get_available_words_for_word1(word1: str):
    """Get all available verbs for a specific subject"""
    if not word_combinations or not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    try:
        available = word_combinations.get_available_list2_words(word1)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    return {
        "word1": word1,
        "available_word2s": available,
        "count": len(available)
    }


@app.get("/available-words/{word1}/{word2}", tags=["Data"])
def get_available_words_for_word1_word2(word1: str, word2: str):
    """Get all available objects for a specific (subject, verb) pair"""
    if not word_combinations or not word_combinations.list1:
        raise HTTPException(status_code=400, detail="CSV not loaded")
    
    try:
        available = word_combinations.get_available_list3_words(word1, word2)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    return {
        "word1": word1,
        "word2": word2,
        "available_word3s": available,
        "count": len(available)
    }


if __name__ == "__main__":
    import uvicorn
    
    if not word_combinations or not word_combinations.list1:
        print("\n" + "="*60)
        print("ERROR: CSV file 'combinations.csv' not found!")
        print("="*60)
        print("\nPlease create a CSV file with the following format:")
        print("\nSubject,Verb,Object")
        print("People,Sitting,Zoo")
        print("People,Sitting,Cows")
        print("People,Sitting,Camera")
        print("People,Sitting,Kitchen")
        print("People,Sitting,Guitar")
        print("...\n")
        exit(1)
    
    print("\n" + "="*60)
    print("CSV Loaded Successfully!")
    stats = word_combinations.get_stats()
    print(f"Subjects: {stats['total_subjects']}")
    print(f"Verbs: {stats['total_verbs']}")
    print(f"Objects: {stats['total_objects']}")
    print(f"Allowed combinations: {stats['total_allowed_combinations']}")
    print("="*60 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8026)