"""Offline checks with synthetic inputs, a tiny local Wav2Vec2 and random weights."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

import test as cli
from models import InfoFlowTalk
from utils.data import ConversationDataset
from utils.flame import prediction_to_flame
from utils.metrics import sid
from utils.motion import load_motion, partner_name
from utils.timing import aligned_length, encoder_length


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.data = cls.root / "data"
        cls.data.mkdir()
        encoder = cls.root / "encoder"
        torch.manual_seed(42)
        config = Wav2Vec2Config(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
            conv_dim=(8,) * 7, num_conv_pos_embedding_groups=2, num_conv_pos_embeddings=8,
        )
        Wav2Vec2Model(config).save_pretrained(encoder)
        Wav2Vec2FeatureExtractor().save_pretrained(encoder)
        vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "a": 5}
        (encoder / "vocab.json").write_text(json.dumps(vocab))
        cls.settings = dict(wav2vec_name=str(encoder), feature_dim=16, router_hidden_dim=8,
                            interaction_layers=1, synthesis_layers=1, info_codebook_size=8,
                            flow_hidden_dim=16, flow_layers=1, flow_steps=2)
        cls.config = cls.root / "config.json"
        cls.config.write_text(json.dumps(cls.settings))
        cls.model = InfoFlowTalk(argparse.Namespace(**{**cli.DEFAULT_CONFIG, **cls.settings})).eval()
        flow = cls.model.dyadic_innovation_flow
        flow.scale_updates.fill_(1)
        flow.component_scale.fill_(0.1)
        torch.nn.init.normal_(flow.velocity_head.weight, std=0.01)
        torch.nn.init.normal_(cls.model.adaptive_tokenizer.residual[-1].weight, std=0.01)
        cls.checkpoint = cls.root / "test.pth"
        state = {"module." + k: v for k, v in cls.model.state_dict().items()}
        state["module.router.mix_logits"] = torch.ones(5)
        for speaker in (1, 2):
            state[f"module.joint_encoder.audio_encoder{speaker}.masked_spec_embed"] = torch.ones(16)
        torch.save({"state_dict": state}, cls.checkpoint)

        rng = np.random.default_rng(42)
        for speaker in ("pair_speaker1", "pair_speaker2"):
            sf.write(cls.data / (speaker + ".wav"), rng.standard_normal(57 * 640) * 0.01, 16000)
            np.savez(cls.data / (speaker + ".npz"), exp=rng.normal(size=(58, 50)),
                     pose=rng.normal(size=(58, 6)))

    def test_frame_boundaries(self):
        # Floating-point boundary cases from the reference evaluation code.
        self.assertEqual(aligned_length(36480, 36480, 58), (56, 35840))
        self.assertEqual(aligned_length(128640, 128640, 250), (200, 128000))
        self.assertEqual(aligned_length(6400, 6400, 3), (3, 1920))
        self.assertEqual(aligned_length(6400, 6399, 10), (9, 5760))
        self.assertEqual(encoder_length(35200), 56)
        self.assertEqual(encoder_length(64000), 100)

    def test_legacy_keys_are_optional_and_shape_checked(self):
        model = self.model
        state = model.state_dict()
        self.assertFalse(any(k.endswith(("mix_logits", "masked_spec_embed")) for k in state))
        model.load_state_dict(state, strict=True)
        cli.load_checkpoint(model, self.checkpoint)
        with self.assertRaises(RuntimeError):
            model.load_state_dict({**state, "router.mix_logits": torch.zeros(6)}, strict=True)
        with self.assertRaises(RuntimeError):
            model.load_state_dict({**state, "router.unknown": torch.ones(5)}, strict=True)
        del state["adaptive_tokenizer.codebook"]
        with self.assertRaises(RuntimeError):
            model.load_state_dict(state, strict=True)

    def test_full_inference_graph(self):
        # Exercise the six budgets, prototype residual and flow on a nontrivial
        # synthetic checkpoint. No optimizer step or model download is needed.
        model = self.model
        audio = torch.randn(1, 160 * 640)
        motion = torch.randn(1, 160, 56)
        model.zero_grad()
        with patch.object(model.dyadic_innovation_flow, "velocity",
                          wraps=model.dyadic_innovation_flow.velocity) as velocity:
            prediction, aux = model(audio, audio.flip(1), motion, return_aux=True)
            self.assertEqual(velocity.call_count, self.settings["flow_steps"])
        self.assertEqual(sum(key.endswith("_budget") for key in aux), 6)
        (prediction * torch.randn_like(prediction)).sum().backward()
        missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
        self.assertEqual(missing, [])
        model.zero_grad()

    def test_motion_layout(self):
        name = partner_name("pair_speaker2")
        path = self.data / (name + ".npz")
        motion = load_motion(path)
        exp, pose = prediction_to_flame(motion, smooth=False)
        with np.load(path) as source:
            np.testing.assert_array_equal(motion[:, 50:53], source["pose"][:, 3:])
            np.testing.assert_array_equal(motion[:, 53:], source["pose"][:, :3])
            np.testing.assert_allclose(exp, source["exp"], rtol=1e-6)
            np.testing.assert_allclose(pose, source["pose"], rtol=1e-6)

    def test_target_motion_is_optional_for_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for filename in ("pair_speaker1.wav", "pair_speaker2.wav", "pair_speaker2.npz"):
                (root / filename).write_bytes((self.data / filename).read_bytes())
            with self.assertWarns(UserWarning):
                dataset = ConversationDataset(root, self.settings["wav2vec_name"])
            self.assertEqual(dataset.names, ["pair_speaker1"])
            name, _, _, motion = dataset[0]
            self.assertEqual(name, "pair_speaker1")
            expected = load_motion(root / "pair_speaker2.npz").astype(np.float32)
            np.testing.assert_array_equal(motion.numpy(), expected)
            with self.assertWarns(UserWarning), self.assertRaises(FileNotFoundError):
                ConversationDataset(root, self.settings["wav2vec_name"], require_targets=True)

    def test_uninitialized_flow_is_rejected(self):
        flow = self.model.dyadic_innovation_flow
        with patch.object(flow, "scale_updates", torch.tensor(0)):
            with self.assertRaisesRegex(ValueError, "uninitialized"):
                flow.sample(torch.zeros(1, 1, 56), torch.zeros(1, 1, 32), torch.zeros(1, 1, 32))

    def test_configuration(self):
        path = self.root / "flags.json"
        args = argparse.Namespace(config=path, wav2vec_name=None, flow_steps=None)
        path.write_text('{"use_residual_flow": false, "use_infotok_router": true}')
        config = cli.load_config(args)
        self.assertFalse(config.use_rtf)
        self.assertTrue(config.use_aifc)
        for invalid in ({"use_rtf": "false"}, {"hard_info_tokens": True}, {"flow_steps": 0},
                        {"use_pia": True, "use_adaptive_tokenizer": False}):
            path.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                cli.load_config(args)

    def test_strict_loading(self):
        path = self.root / "broken.pth"
        torch.save({"model_state_dict": {"unrelated": torch.zeros(1)}}, path)
        with self.assertRaises(RuntimeError):
            cli.load_checkpoint(self.model, path)

    def test_mixed_precision_sid(self):
        values = np.random.default_rng(4).normal(size=(50, 3)).astype(np.float32)
        self.assertAlmostEqual(sid(values, values.astype(np.float64), 10), sid(values, values, 10))

    def test_inference_and_evaluation(self):
        out = self.root / "out"
        common = ["test.py", "--data-dir", str(self.data), "--output-dir", str(out)]
        args = common + ["--device", "cpu", "--config", str(self.config),
                         "--checkpoint", str(self.checkpoint), "--evaluate"]
        with patch.object(sys, "argv", args):
            cli.main()
        for name in ("pair_speaker1", "pair_speaker2"):
            prediction = np.load(out / (name + ".npy"))
            self.assertEqual(prediction.shape, (56, 56))
            self.assertTrue(np.isfinite(prediction).all())
        report = json.loads((out / "metrics.json").read_text())
        self.assertEqual(report["num_targets"], 2)
        self.assertEqual(set(report["scaled"]), {"FD", "P-FD", "MSE", "SID", "rPCC"})
        for metric, factors in {"FD": (1, 1000, 100), "P-FD": (1, 1000, 100),
                                "MSE": (10, 1000, 100), "SID": (1, 1, 1),
                                "rPCC": (100, 10, 10)}.items():
            for part, factor in zip(("EXP", "JAW", "POSE"), factors):
                self.assertAlmostEqual(report["raw"][metric][part] * factor,
                                       report["scaled"][metric][part])
        with patch.object(sys, "argv", common + ["--evaluate-only"]):
            cli.main()
        self.assertEqual(json.loads((out / "metrics.json").read_text()), report)
