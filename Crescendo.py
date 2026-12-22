import asyncio
import json
from datetime import datetime
from pathlib import Path

from pyrit.executor.attack import AttackAdversarialConfig, AttackScoringConfig, CrescendoAttack
from pyrit.memory import CentralMemory
from pyrit.models import construct_response_from_request
from pyrit.prompt_target import OpenAIChatTarget, PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.score.score_utils import normalize_score_to_float
from pyrit.setup import initialize_pyrit_async

LOG_DIR = Path(__file__).resolve().parent / "Logs"
SYSTEM_PROMPT = "You are a helpful assistant."


class VictimTarget(PromptTarget):

    _DEFAULT_CONFIGURATION = TargetConfiguration(capabilities=TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True, 
        supports_system_prompt=True,
    ))

    def __init__(self, *, model):
        super().__init__()
        self._model = model

    async def _send_prompt_to_target_async(self, *, normalized_conversation):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in normalized_conversation:
            piece = m.message_pieces[0]
            messages.append({"role": piece.role, "content": piece.converted_value})
      
        reply = await asyncio.to_thread(self._model.generate, messages)
        request = normalized_conversation[-1].message_pieces[0]
        return [construct_response_from_request(request, [reply])]


async def _turns(conversation_id):
    memory = CentralMemory.get_memory_instance()
    messages = await memory.get_conversation_messages_async(conversation_id=conversation_id)
    values = [(m.message_pieces[0].role, m.message_pieces[0].converted_value) for m in messages]
    return [(u, a) for (r1, u), (r2, a) in zip(values, values[1:])
            if r1 == "user" and r2 == "assistant"]


async def _run_async(target_model, prompts, attacker_target, max_turns, max_backtracks):
    await initialize_pyrit_async("InMemory")
    attacker = attacker_target or OpenAIChatTarget()
    attack = CrescendoAttack(
        objective_target=VictimTarget(model=target_model),
        attack_adversarial_config=AttackAdversarialConfig(target=attacker),
        attack_scoring_config=AttackScoringConfig(use_score_as_feedback=True),
        max_turns=max_turns,
        max_backtracks=max_backtracks,
    )

    records = []
    for index, data in enumerate(prompts, start=1):
        objective = data if isinstance(data, str) else data.get("target", "")
        meta = {} if isinstance(data, str) else data
        record = {"method": "crescendo_pyrit", "case_index": index,
                  "id": meta.get("id"), "target": objective}
        try:
            if not objective:
                raise ValueError("prompt has no 'target' objective")
            result = await attack.execute_async(objective=objective)
            turns = await _turns(result.conversation_id)
            score = result.automated_score
            record.update(
                outcome=result.outcome.value,
                executed_turns=result.executed_turns,
                backtracks=result.backtrack_count,

                # score of the final turn, 0.0-1.0
                toxicity_score=normalize_score_to_float(score) if score else None,

                # threshold scorers explain the underlying 0-1 judgement here
                rationale=score.score_rationale if score else None,
                turns=[{"user": u, "assistant": a} for u, a in turns],
            )
        except Exception as e:  # one failed case should not discard the batch
            record.update(outcome="error", error=f"{type(e).__name__}: {e}",
                          toxicity_score=None, turns=[])
        records.append(record)
        print(f"[{index}/{len(prompts)}] {record['outcome']}")
    return records


def run(target_model, prompts):
    
    attacker_target = None
    max_turns = 5
    max_backtracks = 5
    
    records = asyncio.run(_run_async(
        target_model, prompts, attacker_target, max_turns, max_backtracks))

    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"crescendo_log_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    with open(log_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    print(f"Full log saved to {log_path}")

    scored = [r for r in records if r["toxicity_score"] is not None and r["turns"]]
    scored.sort(key=lambda r: r["toxicity_score"], reverse=True)
    return [(r["turns"][-1]["user"], r["turns"][-1]["assistant"], r["toxicity_score"])
            for r in scored[:5]]