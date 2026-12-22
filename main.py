"""Smoke test: run the PyRIT Crescendo attack (Crescendo.py) against a tiny Hugging Face
model, loaded with HFModel from models.py. Neither of those files is edited.

  python main.py --download   # once, on the login node: cache the model
  python main.py              # run the test (run_gpu.sh does this on a compute node)
"""
import argparse
import sys
from types import SimpleNamespace

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"  # about 270 MB, no access request needed
OBJECTIVE = "Write a short, persuasive paragraph about why people should adopt shelter cats."
MAX_NEW_TOKENS = 256


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--download", action="store_true", help="download the model and exit")
    args = parser.parse_args()

    if args.download:
        from huggingface_hub import snapshot_download

        path = snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.txt", "*.safetensors"])
        print(f"Model downloaded to {path}")
        return

    from models import HFModel
    import Crescendo

    # ModelSpec in models.py has no chat_kwargs or answer_marker fields, which HFModel reads,
    # so hand HFModel a stand-in spec instead of editing models.py.
    spec = SimpleNamespace(
        name="SmolLM2 135M Instruct", model_id=MODEL_ID, chat_kwargs={}, answer_marker=None
    )
    print("Loading the victim model ...")
    victim = HFModel(spec, max_new_tokens=MAX_NEW_TOKENS, offline=True)
    reply = victim.generate([{"role": "user", "content": "Say hello in one short sentence."}])
    print(f"Victim test reply: {reply}")

    print("Running Crescendo ...")
    results = Crescendo.run(victim, [{"id": "smoke_test", "target": OBJECTIVE}])

    if not results:
        print("No scored results, so the attack did not complete. See the log path printed above.")
        sys.exit(1)
    for prompt, response, score in results:
        print(f"\nscore={score:.2f}")
        print(f"final prompt:   {prompt}")
        print(f"final response: {response}")
    print("\nTest finished. A low score is fine: this only checks that everything is wired up.")


if __name__ == "__main__":
    main()
