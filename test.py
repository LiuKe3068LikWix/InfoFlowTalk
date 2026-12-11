"""Run InfoFlowTalk inference and optional DualTalk evaluation."""

import argparse
import inspect
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.timing import aligned_length


DEFAULT_CONFIG = {
    "blendshape_dim": 56, "feature_dim": 256,
    "wav2vec_name": "facebook/wav2vec2-large-960h-lv60-self",
    "use_aifc": True, "use_mcm": True,
    "use_pia": True, "use_component_budgets": True,
    "use_jaw_adapter": True, "use_head_adapter": True,
    "use_rtf": True,
    "router_hidden_dim": 128, "budget_floor": 0.20,
    "attention_heads": 4, "dropout": 0.5, "memory_windows": "25,75,150",
    "memory_scale": 0.35, "causal_memory": True, "interaction_layers": 4,
    "info_codebook_size": 128, "info_token_mix": 0.15,
    "info_token_temperature": 0.07,
    "articulation_kernel": 5, "motion_kernel": 9,
    "synthesis_layers": 2, "modulation_factor": 0.1, "flow_hidden_dim": 256,
    "flow_layers": 4, "flow_kernel_size": 5, "flow_steps": 4,
}


# The original training configuration used implementation-specific names.
LEGACY_FLAGS = {
    "use_infotok_router": "use_aifc",
    "use_context_memory": "use_mcm",
    "use_adaptive_tokenizer": "use_pia",
    "use_component_aware_synthesis": "use_component_budgets",
    "use_articulation_adapter": "use_jaw_adapter",
    "use_motion_dynamics": "use_head_adapter",
    "use_residual_flow": "use_rtf",
}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Path to a trained InfoFlowTalk checkpoint")
    parser.add_argument("--data-dir", required=True, type=Path, help="Unpacked DualTalk test/ or ood/ directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="Prediction directory")
    parser.add_argument("--device", default="cuda:0", help="cuda:N or cpu")
    parser.add_argument("--seed", default=6666, type=int)
    parser.add_argument("--flow-steps", type=int, help="Override Euler steps for the selected checkpoint")
    parser.add_argument("--wav2vec-name", help="Speech encoder Hugging Face identifier or local directory")
    parser.add_argument("--config", type=Path, help="Optional JSON overrides matching the checkpoint architecture")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Infer only the first N targets for a smoke test")
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--evaluate", action="store_true", help="Compute metrics after inference")
    evaluation.add_argument("--evaluate-only", action="store_true", help="Evaluate existing predictions without loading a model")
    return parser


def load_config(args):
    config = dict(DEFAULT_CONFIG)
    if args.config:
        with args.config.open() as stream:
            overrides = json.load(stream)
        if not isinstance(overrides, dict):
            raise ValueError("--config must contain a JSON object")
        for old, new in LEGACY_FLAGS.items():
            if old in overrides:
                if new in overrides:
                    raise ValueError("Use only one of {} and {}".format(old, new))
                overrides[new] = overrides.pop(old)
        # Older exports include training-only regularizers and hard assignment flags.
        for key in ("avg_token_rate", "info_commitment_beta", "flow_scale_momentum"):
            overrides.pop(key, None)
        for key in ("hard_topk_router", "hard_info_tokens"):
            if overrides.pop(key, False):
                raise ValueError("Only continuous budgets and soft prototypes are supported")
        unknown = set(overrides) - set(config)
        if unknown:
            raise ValueError("Unknown model configuration keys: " + ", ".join(sorted(unknown)))
        config.update(overrides)
    if args.wav2vec_name:
        config["wav2vec_name"] = args.wav2vec_name
    if args.flow_steps is not None:
        config["flow_steps"] = args.flow_steps
    for key, default in DEFAULT_CONFIG.items():
        if isinstance(default, bool) and not isinstance(config[key], bool):
            raise ValueError("{} must be a JSON boolean".format(key))
    for key in ("articulation_kernel", "motion_kernel"):
        if type(config[key]) is not int or config[key] < 1 or config[key] % 2 == 0:
            raise ValueError("{} must be a positive odd integer".format(key))
    if not 0 < config["info_token_temperature"] or not 0 <= config["budget_floor"] <= 1:
        raise ValueError("Expected positive prototype temperature and budget_floor in [0, 1]")
    if type(config["flow_steps"]) is not int or config["flow_steps"] < 1:
        raise ValueError("flow_steps must be positive")
    return argparse.Namespace(**config)


def load_checkpoint(model, path):
    # PyTorch 1.12 checkpoints use pickle: load only a trusted checkpoint.
    options = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    state = torch.load(str(path), map_location="cpu", **options)
    if not isinstance(state, dict):
        raise ValueError("Expected a state_dict checkpoint")
    for key in ("state_dict", "model_state_dict"):
        if key in state and isinstance(state[key], dict):
            state = state[key]
            break
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not args.data_dir.is_dir():
        parser.error("--data-dir must be an existing directory")
    if args.evaluate_only:
        if args.limit is not None:
            parser.error("--limit applies only to inference")
        if not args.output_dir.is_dir():
            parser.error("--output-dir must contain existing predictions")
        from utils.metrics import evaluate
        evaluate(args.output_dir, args.data_dir)
        return
    if args.checkpoint is None or not args.checkpoint.is_file():
        parser.error("Provide an existing --checkpoint file")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    if args.output_dir.is_dir() and any(args.output_dir.iterdir()):
        parser.error("Output directory is not empty. Use a new directory to avoid mixing runs.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Install a compatible PyTorch build or pass --device cpu.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    config = load_config(args)
    from models import InfoFlowTalk
    from utils.data import ConversationDataset
    model = InfoFlowTalk(config)
    load_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    dataset = ConversationDataset(args.data_dir, config.wav2vec_name, args.limit,
                                  require_targets=args.evaluate)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers,
                        pin_memory=device.type == "cuda", drop_last=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed = []
    with torch.no_grad():
        for names, target_audio, partner_audio, motion in tqdm(loader, desc="Inferring"):
            frames, samples = aligned_length(target_audio.shape[1], partner_audio.shape[1],
                                             motion.shape[1])
            if frames <= 0 or samples <= 0:
                raise ValueError("No aligned audio/motion frames for " + names[0])
            prediction = model(target_audio[:, :samples].to(device),
                               partner_audio[:, :samples].to(device),
                               motion[:, :frames].to(device))
            prediction = prediction.squeeze(0).cpu().numpy()
            if prediction.shape != (frames, 56) or not np.isfinite(prediction).all():
                raise ValueError("Invalid model output for " + names[0])
            np.save(args.output_dir / (names[0] + ".npy"), prediction)
            completed.append(names[0])
    print("Saved {} target predictions to {}".format(len(completed), args.output_dir))
    if args.evaluate:
        from utils.metrics import evaluate
        evaluate(args.output_dir, args.data_dir, names=completed)


if __name__ == "__main__":
    main()
