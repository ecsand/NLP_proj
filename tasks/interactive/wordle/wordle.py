# tasks/wordle/wordle_engine.py
from typing import List, Dict, Any

class WordleEngine:
    def __init__(self, target_word: str, max_guesses: int = 6):
        self.target_word = target_word.upper().strip()
        self.max_guesses = max_guesses
        self.guesses_made: List[str] = []
        self.is_solved = False
        self.score = None  # Turn index when solved

    def get_game_state(self) -> Dict[str, Any]:
        """Generates a structural snapshot representation matching the Octordle schema."""
        state = {
            "max_guesses": self.max_guesses,
            "current_turn": len(self.guesses_made) + 1,
            "guesses_history": self.guesses_made,
            "all_boards_complete": self.is_solved,
            "boards": {
                "board_1": {
                    "is_solved": self.is_solved,
                    "solved_on_turn": self.score,
                    "history": []
                }
            }
        }
        
        # Build identical historical feedback dictionaries
        for guess in self.guesses_made:
            feedback = self._evaluate_guess(guess, self.target_word)
            state["boards"]["board_1"]["history"].append({
                "guess": guess,
                "feedback": feedback
            })
            
        return state

    def submit_guess(self, guess: str) -> Dict[str, Any]:
        """Submits a 5-letter guess string and updates the engine state."""
        guess = guess.upper().strip()
        if len(guess) != 5:
            raise ValueError("Guess must be exactly 5 letters.")
        
        self.guesses_made.append(guess)
        current_turn = len(self.guesses_made)
        
        if guess == self.target_word:
            self.is_solved = True
            self.score = current_turn
            
        return self.get_game_state()

    def _evaluate_guess(self, guess: str, target: str) -> List[str]:
        """Calculates standard Wordle color constraint mappings."""
        result = ["⬛"] * 5
        target_chars = list(target)
        guess_chars = list(guess)
        
        # First Pass: Green matches
        for i in range(5):
            if guess_chars[i] == target_chars[i]:
                result[i] = "🟩"
                target_chars[i] = None
                guess_chars[i] = None
                
        # Second Pass: Yellow hints
        for i in range(5):
            if guess_chars[i] is not None:
                if guess_chars[i] in target_chars:
                    result[i] = "🟨"
                    target_chars[target_chars.index(guess_chars[i])] = None
        return result