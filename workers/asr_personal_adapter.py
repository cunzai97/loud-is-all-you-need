"""Stable desktop release: the inference worker uses the selected original model.
No user scripts, checkpoints or executable modules are loaded from the corpus.
"""
def apply(model, model_path, device):
    return {"version": "base", "state": "default"}
