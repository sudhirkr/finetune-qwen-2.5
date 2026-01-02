#!/usr/bin/env python3
"""
Boundary Error Post-Processor for NER
Fixes common boundary detection issues without retraining the model.

Based on error analysis showing 32% of errors are boundary-related:
- Missing trailing punctuation (--, ', ., ;)
- Missing possessives ('s, s')
- Extra leading articles (the, a, an)
- Extra leading prepositions (over, about, around, since)
"""

import re
from typing import List, Tuple, Dict, Optional


class BoundaryPostProcessor:
    """Post-processes NER predictions to fix boundary errors."""
    
    def __init__(self):
        # Common trailing punctuation patterns for organizations
        self.org_trailing_patterns = [
            r'\s*--',  # Double dash
            r'\s*-',   # Single dash
            r"'s",     # Possessive
            r"s'",     # Plural possessive
        ]
        
        # Leading words to remove (articles, prepositions)
        self.leading_removals = [
            'the ', 'The ', 'THE ',
            'a ', 'A ',
            'an ', 'An ', 'AN ',
            'over ', 'Over ',
            'about ', 'About ',
            'around ', 'Around ',
            'since ', 'Since ',
            'near ', 'Near ',
            'at ', 'At ',
        ]
        
        # Patterns that should be included in entity boundaries
        self.include_patterns = {
            'ORG': [
                r"'s\b",           # Possessive (Moody's)
                r"\s+--",          # Trailing dashes
                r"\s+Inc\.",       # Incorporated
                r"\s+Corp\.",      # Corporation
                r"\s+Co\.",        # Company
                r"\s+Ltd\.",       # Limited
                r"\s+LLC",         # Limited Liability Company
                r"\s+&\s+Co\b",    # & Company
            ],
            'PERSON': [
                r"'s\b",           # Possessive (John's)
            ],
            'GPE': [
                r"'s\b",           # Possessive (U.S.'s)
            ],
        }
        
        # Numeric entity patterns
        self.numeric_patterns = {
            'CARDINAL': r'^\d+(\s*[,\.]\s*\d+)*$|^(one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion)$',
            'ORDINAL': r'^(first|second|third|\d+(st|nd|rd|th))$',
            'PERCENT': r'%|percent',
            'MONEY': r'\$|dollar|euro|pound|yen|currency',
        }
    
    def find_entity_in_text(self, text: str, entity_value: str, start_pos: int = 0) -> Optional[Tuple[int, int]]:
        """
        Find the position of an entity in the text, handling case variations.
        Returns (start_index, end_index) or None if not found.
        """
        # Try exact match first
        idx = text.find(entity_value, start_pos)
        if idx != -1:
            return (idx, idx + len(entity_value))
        
        # Try case-insensitive match
        lower_text = text.lower()
        lower_entity = entity_value.lower()
        idx = lower_text.find(lower_entity, start_pos)
        if idx != -1:
            return (idx, idx + len(entity_value))
        
        return None
    
    def fix_trailing_punctuation(self, entity_type: str, entity_value: str, 
                                  original_text: str) -> str:
        """
        Add missing trailing punctuation based on context in original text.
        """
        # Find entity in text
        pos = self.find_entity_in_text(original_text, entity_value)
        if pos is None:
            return entity_value
        
        start_idx, end_idx = pos
        
        # Check what follows the entity in the original text
        remaining_text = original_text[end_idx:end_idx + 10]  # Look ahead 10 chars
        
        # For ORG entities, check for common trailing patterns
        if entity_type == 'ORG':
            # Check for " --"
            if remaining_text.startswith(' --'):
                return entity_value + ' --'
            elif remaining_text.startswith('--'):
                return entity_value + '--'
            
            # Check for possessive 's
            if remaining_text.startswith("'s"):
                return entity_value + "'s"
            
            # Check for period (Corp., Inc., etc.)
            if remaining_text.startswith('.'):
                return entity_value + '.'
        
        # For PERSON entities, check for possessive
        if entity_type == 'PERSON':
            if remaining_text.startswith("'s"):
                return entity_value + "'s"
        
        # For GPE entities
        if entity_type == 'GPE':
            if remaining_text.startswith("'s"):
                return entity_value + "'s"
            # Handle cases like "non-U.S."
            if remaining_text.startswith('.'):
                return entity_value + '.'
        
        return entity_value
    
    def remove_leading_words(self, entity_value: str) -> str:
        """
        Remove leading articles and prepositions that shouldn't be part of entities.
        """
        original = entity_value
        
        # Keep removing leading words until none match
        changed = True
        while changed:
            changed = False
            for prefix in self.leading_removals:
                if entity_value.startswith(prefix):
                    entity_value = entity_value[len(prefix):]
                    changed = True
                    break
        
        # Don't return empty string
        return entity_value if entity_value.strip() else original
    
    def fix_possessive_boundaries(self, entity_type: str, entity_value: str,
                                   original_text: str) -> str:
        """
        Fix missing possessive markers ('s, s').
        """
        # Find entity in text
        pos = self.find_entity_in_text(original_text, entity_value)
        if pos is None:
            return entity_value
        
        start_idx, end_idx = pos
        remaining_text = original_text[end_idx:end_idx + 5]  # Look ahead more
        
        # Check if possessive follows (with optional space)
        if remaining_text.startswith("'s") and not entity_value.endswith("'s"):
            return entity_value + "'s"
        elif remaining_text.startswith(" 's") and not entity_value.endswith("'s"):
            return entity_value + " 's"
        elif remaining_text.startswith("s'") and not entity_value.endswith("s'"):
            return entity_value + "s'"
        elif remaining_text.startswith(" s'") and not entity_value.endswith("s'"):
            return entity_value + " s'"
        
        return entity_value
    
    def fix_compound_entities(self, entity_type: str, entity_value: str,
                              original_text: str) -> str:
        """
        Fix compound entities like "non-U.S." that might be split.
        """
        # Don't add prefix if entity already has it
        if '-' in entity_value:
            return entity_value
        
        # Find entity in text
        pos = self.find_entity_in_text(original_text, entity_value)
        if pos is None:
            return entity_value
        
        start_idx, end_idx = pos
        
        # Look for hyphenated prefix
        prefix_text = original_text[max(0, start_idx - 10):start_idx]
        
        # Common prefixes for GPE
        if entity_type == 'GPE':
            prefixes = ['non-', 'anti-', 'pro-', 'pre-', 'post-']
            for prefix in prefixes:
                if prefix_text.endswith(prefix):
                    # Only add if the full compound form exists in text
                    compound = prefix + entity_value
                    if compound in original_text:
                        return compound
        
        return entity_value
    
    def normalize_numeric_entity(self, entity_type: str, entity_value: str) -> Tuple[str, str]:
        """
        Fix numeric entity type based on value patterns.
        This helps with type confusion for numeric entities.
        """
        value_lower = entity_value.lower()
        
        # Check for percent
        if '%' in entity_value or 'percent' in value_lower:
            return 'PERCENT', entity_value
        
        # Check for money
        if any(symbol in entity_value for symbol in ['$', '£', '€', '¥']):
            return 'MONEY', entity_value
        if any(word in value_lower for word in ['dollar', 'euro', 'pound', 'yen']):
            return 'MONEY', entity_value
        
        # Check for ordinal
        if re.search(r'\b(first|second|third|\d+(st|nd|rd|th))\b', value_lower):
            return 'ORDINAL', entity_value
        
        # Check for quantity (has units)
        if re.search(r'\d+\s*(kg|lb|meter|mile|gallon|liter|cup|ounce)', value_lower):
            return 'QUANTITY', entity_value
        
        # Check for "basis points" - should be CARDINAL, not MONEY
        if 'basis point' in value_lower:
            # Extract just the number
            match = re.search(r'\d+', entity_value)
            if match:
                return 'CARDINAL', match.group()
        
        # Word numbers vs digit numbers
        word_numbers = ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 
                       'eight', 'nine', 'ten', 'single', 'double', 'triple']
        if value_lower in word_numbers:
            # Map common word numbers to digits
            word_to_digit = {
                'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
                'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10',
                'single': '1', 'double': '2', 'triple': '3'
            }
            if value_lower in word_to_digit:
                return 'CARDINAL', word_to_digit[value_lower]
        
        return entity_type, entity_value
    
    def fix_entity_boundary(self, entity_type: str, entity_value: str, 
                           original_text: str) -> Tuple[str, str]:
        """
        Main function to fix a single entity's boundaries.
        Returns (fixed_type, fixed_value).
        """
        # Step 1: Remove leading articles/prepositions
        fixed_value = self.remove_leading_words(entity_value)
        
        # Step 2: Fix trailing punctuation
        fixed_value = self.fix_trailing_punctuation(entity_type, fixed_value, original_text)
        
        # Step 3: Fix possessives
        fixed_value = self.fix_possessive_boundaries(entity_type, fixed_value, original_text)
        
        # Step 4: Fix compound entities
        fixed_value = self.fix_compound_entities(entity_type, fixed_value, original_text)
        
        # Step 5: Normalize numeric entities (also fixes type)
        fixed_type, fixed_value = self.normalize_numeric_entity(entity_type, fixed_value)
        
        # Step 6: Clean up whitespace
        fixed_value = ' '.join(fixed_value.split())
        
        return fixed_type, fixed_value
    
    def process_entities(self, entities: List[Tuple[str, str]], 
                        original_text: str) -> List[Tuple[str, str]]:
        """
        Process a list of entities and fix boundary errors.
        
        Args:
            entities: List of (entity_type, entity_value) tuples
            original_text: The original text from which entities were extracted
            
        Returns:
            List of (entity_type, entity_value) tuples with fixed boundaries
        """
        fixed_entities = []
        
        for entity_type, entity_value in entities:
            fixed_type, fixed_value = self.fix_entity_boundary(
                entity_type, entity_value, original_text
            )
            fixed_entities.append((fixed_type, fixed_value))
        
        return fixed_entities
    
    def process_batch(self, predictions: List[Dict], original_texts: List[str]) -> List[Dict]:
        """
        Process a batch of predictions.
        
        Args:
            predictions: List of dicts with 'pred_entities' and 'truth_entities'
            original_texts: List of original input texts
            
        Returns:
            List of dicts with fixed 'pred_entities'
        """
        if len(predictions) != len(original_texts):
            raise ValueError("Number of predictions must match number of original texts")
        
        fixed_predictions = []
        
        for pred, text in zip(predictions, original_texts):
            pred_entities = pred.get('pred_entities', [])
            truth_entities = pred.get('truth_entities', [])
            
            # Fix predicted entities
            fixed_pred = self.process_entities(pred_entities, text)
            
            fixed_predictions.append({
                'pred_entities': fixed_pred,
                'truth_entities': truth_entities,  # Keep truth as-is
            })
        
        return fixed_predictions


def test_boundary_processor():
    """Test the boundary post-processor with examples from error analysis."""
    processor = BoundaryPostProcessor()
    
    test_cases = [
        # (entity_type, entity_value, original_text, expected_output)
        ('ORG', 'Dow Chemical Co.', 'Dow Chemical Co. --', 'Dow Chemical Co. --'),
        ('ORG', 'Moody', "Moody 's Investors Service", "Moody 's"),
        ('ORG', 'Federal Home Loan Mortgage Corp.', 'Federal Home Loan Mortgage Corp. --', 
         'Federal Home Loan Mortgage Corp. --'),
        ('DATE', 'over 10 - year', 'over 10 - year Treasury', '10 - year'),
        ('GPE', 'U.S.', 'non-U.S. markets', 'non-U.S.'),  # Should add prefix when in compound
        ('CARDINAL', 'single', 'single - A - 1 rating', '1'),
        ('CARDINAL', '200 basis points', '200 basis points over', '200'),
        ('QUANTITY', 'a cup', 'add a cup of sugar', 'cup'),
        ('DATE', 'the spring', 'in the spring or summer', 'spring'),
    ]
    
    print("Testing Boundary Post-Processor")
    print("=" * 80)
    
    for entity_type, entity_value, original_text, expected in test_cases:
        fixed_type, fixed_value = processor.fix_entity_boundary(
            entity_type, entity_value, original_text
        )
        
        status = "✓" if fixed_value == expected else "✗"
        print(f"{status} {entity_type}: '{entity_value}' → '{fixed_value}'")
        if fixed_value != expected:
            print(f"  Expected: '{expected}'")
        print(f"  Context: '{original_text}'")
        print()


if __name__ == '__main__':
    test_boundary_processor()
