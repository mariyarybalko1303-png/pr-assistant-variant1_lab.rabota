from typing import Any, Dict, List

class FaithfulnessJudge:
    """Обгортка над моделлю-суддею: невдала відповідь завжди дає 'not_evaluated'."""
    def __init__(self, model: Any, prompt_version: str = "judge-v1"):
        self.model = model
        self.prompt_version = prompt_version

    def evaluate(self, question: str, reply: str, fragments: List[Dict[str, Any]]) -> Dict[str, Any]:
        try:
            res = self.model.judge(
                inputs=question,
                outputs=reply,
                context="\n\n".join(f"[{f.get('chunk_id', '')}]\n{f.get('content', '')}" for f in fragments),
            )
            if not isinstance(res, dict) or not isinstance(res.get("score"), bool):
                return {"key": "faithfulness", "score": "not_evaluated", "comment": "Invalid judge schema"}
            return {
                "key": "faithfulness",
                "score": res["score"],
                "comment": str(res.get("comment", "")),
            }
        except Exception as exc:
            return {
                "key": "faithfulness",
                "score": "not_evaluated",
                "error": type(exc).__name__,
            }
