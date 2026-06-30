
from typing import List, Dict, Any

class OctordleEngine:
    def __init__(self, target_words: List[str], max_guesses: int = 13):
        assert len(target_words) == 8, "Octordle requires exactly 8 target words."
        self.target_words = [w.upper() for w in target_words]
        self.max_guesses = max_guesses
        self.guesses_made: List[str] = []
        # Tracks whether a specific board index (0-7) has been successfully solved
        self.boards_solved = [False] * 8
        self.scores = [None] * 8  # Records the turn index when solved

    def get_game_state(self) -> Dict[str, Any]:
        """Generates a comprehensive snapshot representation for the Agent context window."""
        state = {
            "max_guesses": self.max_guesses,
            "current_turn": len(self.guesses_made) + 1,
            "guesses_history": self.guesses_made,
            "all_boards_complete": all(self.boards_solved),
            "boards": {}
        }
        
        # Build the feedback matrices for each of the 8 boards
        for idx, target in enumerate(self.target_words):
            board_key = f"board_{idx + 1}"
            state["boards"][board_key] = {
                "is_solved": self.boards_solved[idx],
                "solved_on_turn": self.scores[idx],
                "history": []
            }
            
            # Reconstruct the exact history of feedback arrays for this specific board
            for guess in self.guesses_made:
                feedback = self._evaluate_guess(guess, target)
                state["boards"][board_key]["history"].append({
                    "guess": guess,
                    "feedback": feedback
                })
        return state

    def submit_guess(self, guess: str) -> Dict[str, Any]:
        """Submits a guess string, updates internal board states, and returns the new state."""
        guess = guess.upper().strip()
        if len(guess) != 5:
            raise ValueError("Guess must be exactly 5 letters.")
        
        self.guesses_made.append(guess)
        current_turn = len(self.guesses_made)
        
        for idx, target in enumerate(self.target_words):
            if not self.boards_solved[idx]:
                if guess == target:
                    self.boards_solved[idx] = True
                    self.scores[idx] = current_turn
                    
        return self.get_game_state()

    def _evaluate_guess(self, guess: str, target: str) -> List[str]:
        """Calculates standard Wordle color constraints mapping array."""
        result = ["⬛"] * 5
        target_chars = list(target)
        guess_chars = list(guess)
        
        # First Pass: Green hits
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