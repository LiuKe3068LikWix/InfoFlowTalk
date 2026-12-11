"""Inference-only model extracted from the original InfoFlowTalk architecture.

The inference layers retain their original checkpoint paths and initialization order.
Call model.eval() before prediction. The optional auxiliary output contains
inference diagnostics only, not training objectives. wav2vec_name may be a
Hugging Face model identifier or a local pretrained-model directory.
"""

import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio_encoder import Wav2Vec2Model
from utils.timing import encoder_length


def _get_arg(args, name, default):
    return getattr(args, name, default)


def _parse_int_list(value, default):
    if value is None:
        return default
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
        return [int(item) for item in items] if items else default
    if isinstance(value, Iterable):
        return [int(item) for item in value]
    return default


def channel_entropy(feat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    prob = F.softmax(feat.abs(), dim=-1)
    entropy = -(prob * torch.log(prob + eps)).sum(dim=-1, keepdim=True)
    return entropy / math.log(feat.shape[-1] + eps)


def temporal_delta(feat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    diff = feat[:, 1:] - feat[:, :-1]
    diff = torch.norm(diff, dim=-1, keepdim=True)
    diff = F.pad(diff, (0, 0, 1, 0), mode="constant", value=0.0)
    return diff / diff.amax(dim=1, keepdim=True).clamp_min(eps)


def relative_budget_modulate(feat: torch.Tensor, gate: torch.Tensor, strength: float = 0.35) -> torch.Tensor:
    """Relative Feature Modulation (RFM), as in Eqs. 1 and 5."""
    if gate is None:
        return feat
    gate = gate.clamp(0.0, 1.0)
    centered = gate - gate.mean(dim=1, keepdim=True)
    scale = (1.0 + strength * centered).clamp(1.0 - strength, 1.0 + strength)
    return feat * scale


class DualSpeakerJointEncoder(nn.Module):
    def __init__(self, blendshape_dim=56, feature_dim=256, wav2vec_name=None):
        super().__init__()
        wav2vec_name = wav2vec_name or "facebook/wav2vec2-large-960h-lv60-self"

        self.audio_encoder1 = Wav2Vec2Model.from_pretrained(wav2vec_name)
        self.audio_encoder2 = Wav2Vec2Model.from_pretrained(wav2vec_name)
        for encoder in (self.audio_encoder1, self.audio_encoder2):
            encoder.feature_extractor._freeze_parameters()
            # SpecAugment is training-only. Drop its embedding after pretrained
            # initialization so the reference random-number sequence is intact.
            if hasattr(encoder, "masked_spec_embed"):
                del encoder.masked_spec_embed

        wav_dim = getattr(self.audio_encoder1.config, "hidden_size", 1024)
        self.audio_projection = nn.Linear(wav_dim, feature_dim)
        self.blendshape_encoder = nn.Sequential(
            nn.Linear(blendshape_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 2, feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, audio1, audio2, blendshape):
        frame_num = encoder_length(audio1.shape[1])
        audio_feat1 = self.audio_encoder1(audio1, frame_num=frame_num).last_hidden_state
        audio_feat2 = self.audio_encoder2(audio2, frame_num=frame_num).last_hidden_state
        audio_feat1 = self.audio_projection(audio_feat1)
        audio_feat2 = self.audio_projection(audio_feat2)
        blendshape_feat = self.blendshape_encoder(blendshape)
        min_len = min(audio_feat1.shape[1], audio_feat2.shape[1], blendshape_feat.shape[1])
        return audio_feat1[:, :min_len], audio_feat2[:, :min_len], blendshape_feat[:, :min_len]


class AdaptiveInformationFlowController(nn.Module):
    """AIFC. Estimate three stage-wise and three component-wise budgets."""

    def __init__(
        self,
        hidden_dim=128,
        budget_floor=0.20,
    ):
        super().__init__()
        self.budget_floor = budget_floor
        self.router = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.temporal_head = nn.Linear(hidden_dim, 1)
        self.interaction_head = nn.Linear(hidden_dim, 1)
        self.synthesis_head = nn.Linear(hidden_dim, 1)
        self.expression_head = nn.Linear(hidden_dim, 1)
        self.articulation_head = nn.Linear(hidden_dim, 1)
        self.motion_head = nn.Linear(hidden_dim, 1)

    def _budget(self, raw_score):
        return self.budget_floor + (1.0 - self.budget_floor) * torch.sigmoid(raw_score)

    def forward(self, audio_feat1, audio_feat2, blendshape_feat):
        h_a1 = channel_entropy(audio_feat1)
        h_a2 = channel_entropy(audio_feat2)
        h_bs = channel_entropy(blendshape_feat)
        h_cross = channel_entropy(audio_feat2 - blendshape_feat)
        h_dialogue = channel_entropy(audio_feat1 - audio_feat2)
        d_a1 = temporal_delta(audio_feat1)
        d_a2 = temporal_delta(audio_feat2)
        d_bs = temporal_delta(blendshape_feat)

        router_in = torch.cat([h_a1, h_a2, h_bs, h_cross, h_dialogue, d_a1, d_a2, d_bs], dim=-1)
        hidden = self.router(router_in)
        temporal_budget = self._budget(self.temporal_head(hidden))
        interaction_budget = self._budget(self.interaction_head(hidden))
        synthesis_budget = self._budget(self.synthesis_head(hidden))
        expression_budget = self._budget(self.expression_head(hidden))
        articulation_budget = self._budget(self.articulation_head(hidden))
        motion_budget = self._budget(self.motion_head(hidden))

        budgets = {
            "temporal_budget": temporal_budget,
            "interaction_budget": interaction_budget,
            "synthesis_budget": synthesis_budget,
            "expression_budget": expression_budget,
            "articulation_budget": articulation_budget,
            "motion_budget": motion_budget,
        }
        aux = {
            "audio_entropy_1": h_a1,
            "audio_entropy_2": h_a2,
            "blendshape_entropy": h_bs,
            "cross_entropy": h_cross,
            "dialogue_entropy": h_dialogue,
            "delta_audio_1": d_a1,
            "delta_audio_2": d_a2,
            "delta_blendshape": d_bs,
            **budgets,
        }
        return budgets, aux


class MultiScaleConversationalMemory(nn.Module):
    """MCM (Eq. 2). Pool partner context and apply the memory injection gate (MIG)."""

    def __init__(self, feature_dim=256, windows=(25, 75, 150), memory_scale=0.35, causal=True):
        super().__init__()
        self.windows = tuple(max(1, int(window)) for window in windows)
        self.memory_scale = memory_scale
        self.causal = causal
        self.query = nn.Linear(feature_dim * 2, feature_dim)
        self.key = nn.Linear(feature_dim * 2, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        self.gate = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, 1),
            nn.Sigmoid(),
        )
        self.out = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, feature_dim))

    def _pool_slots(self, feat: torch.Tensor, window: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled = F.avg_pool1d(
            feat.transpose(1, 2),
            kernel_size=window,
            stride=window,
            ceil_mode=True,
            count_include_pad=False,
        ).transpose(1, 2)
        positions = torch.arange(pooled.shape[1], device=feat.device) * window
        return pooled, positions

    def forward(self, temporal_feat, blendshape_feat, frame_gate=None):
        base_feat = 0.5 * (temporal_feat + blendshape_feat)
        slots = []
        slot_positions = []
        for window in self.windows:
            pooled, positions = self._pool_slots(base_feat, window)
            slots.append(pooled)
            slot_positions.append(positions)

        memory_slots = torch.cat(slots, dim=1)
        positions = torch.cat(slot_positions, dim=0)
        query = self.query(torch.cat([temporal_feat, blendshape_feat], dim=-1))
        key = self.key(torch.cat([memory_slots, memory_slots], dim=-1))
        value = self.value(memory_slots)
        logits = torch.matmul(query, key.transpose(1, 2)) / math.sqrt(query.shape[-1])

        if self.causal:
            frame_positions = torch.arange(temporal_feat.shape[1], device=temporal_feat.device).unsqueeze(1)
            causal_mask = positions.unsqueeze(0) <= frame_positions
            logits = logits.masked_fill(~causal_mask.unsqueeze(0), -1e4)

        attn = F.softmax(logits, dim=-1)
        memory_context = torch.matmul(attn, value)
        memory_gate = self.gate(torch.cat([temporal_feat, blendshape_feat], dim=-1))
        if frame_gate is not None:
            memory_gate = memory_gate * frame_gate.clamp(0.0, 1.0)
        enhanced = temporal_feat + self.memory_scale * memory_gate * self.out(memory_context)
        aux = {
            "memory_gate_mean": memory_gate.mean(),
            "memory_attention_entropy": (-(attn * torch.log(attn.clamp_min(1e-8))).sum(dim=-1)).mean(),
        }
        return enhanced, aux


class PrototypeGuidedInteractionAdaptation(nn.Module):
    """PIA (Eqs. 3–4). Soft prototype assignment and residual injection (RIG)."""

    def __init__(
        self,
        feature_dim=512,
        codebook_size=128,
        token_mix=0.15,
        temperature=0.07,
    ):
        super().__init__()
        self.token_mix = token_mix
        self.temperature = temperature
        self.norm = nn.LayerNorm(feature_dim)
        self.to_code = nn.Linear(feature_dim, feature_dim)
        self.codebook = nn.Parameter(torch.randn(codebook_size, feature_dim) / math.sqrt(feature_dim))
        self.residual = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, feat, information_gate=None, return_token=False):
        encoded = self.to_code(self.norm(feat))
        logits = torch.matmul(
            F.normalize(encoded, dim=-1),
            F.normalize(self.codebook, dim=-1).transpose(0, 1),
        ) / self.temperature
        probs = F.softmax(logits, dim=-1)
        quantized = torch.matmul(probs, self.codebook)

        if information_gate is None:
            information_gate = feat.new_ones(feat.shape[0], feat.shape[1], 1)
        information_gate = information_gate.clamp(0.0, 1.0)

        residual = self.residual(quantized - encoded)
        adapted = feat + self.token_mix * information_gate * residual

        avg_probs = probs.mean(dim=(0, 1))
        usage_entropy = -(avg_probs * torch.log(avg_probs.clamp_min(1e-8))).sum()
        aux = {
            "info_token_gate_mean": information_gate.mean(),
            "info_token_perplexity": torch.exp(usage_entropy),
            "info_token_entropy": usage_entropy,
        }
        if return_token:
            return adapted, aux, quantized
        return adapted, aux


class TemporalFlowBlock(nn.Module):
    """A lightweight dilated temporal block for motion trajectories."""

    def __init__(self, hidden_dim, kernel_size, dilation):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.temporal_norm = nn.LayerNorm(hidden_dim)
        self.temporal_conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=hidden_dim,
        )
        self.channel_norm = nn.LayerNorm(hidden_dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 3),
            nn.SiLU(),
            nn.Linear(hidden_dim * 3, hidden_dim),
        )

    def forward(self, feat):
        temporal = self.temporal_norm(feat)
        temporal = self.temporal_conv(temporal.transpose(1, 2)).transpose(1, 2)
        feat = feat + temporal
        return feat + self.channel_mlp(self.channel_norm(feat))


class ResidualTrajectoryFlow(nn.Module):
    """RTF (Eqs. 6–8). Integrate the conditional velocity field with Euler steps.

    Stored component scales and scale_updates are retained for compatibility
    with the trained checkpoint. Inference never updates these statistics.
    """

    def __init__(
        self,
        feature_dim=512,
        motion_dim=56,
        hidden_dim=256,
        num_layers=4,
        kernel_size=5,
        inference_steps=4,
    ):
        super().__init__()
        if motion_dim != 56:
            raise ValueError("Trajectory flow expects the 56D DualTalk motion layout.")
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("flow_kernel_size must be an odd integer of at least 3.")
        if num_layers < 1:
            raise ValueError("flow_layers must be positive.")
        if inference_steps < 1:
            raise ValueError("flow_steps must be positive.")

        self.motion_dim = motion_dim
        self.inference_steps = inference_steps
        self.motion_projection = nn.Linear(motion_dim * 2, hidden_dim)
        self.condition_projection = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.temporal_blocks = nn.ModuleList([
            TemporalFlowBlock(hidden_dim, kernel_size, dilation=2 ** layer_idx)
            for layer_idx in range(num_layers)
        ])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.velocity_head = nn.Linear(hidden_dim, motion_dim)
        nn.init.zeros_(self.velocity_head.weight)
        nn.init.zeros_(self.velocity_head.bias)

        self.register_buffer("component_scale", torch.ones(3))
        self.register_buffer("scale_updates", torch.zeros((), dtype=torch.long))

    def _expanded_scale(self, reference):
        scale = self.component_scale.to(dtype=reference.dtype).clamp_min(1e-4)
        expanded = torch.cat([
            scale[0].expand(50),
            scale[1].expand(3),
            scale[2].expand(3),
        ])
        return expanded.view(1, 1, self.motion_dim)

    def velocity(self, state, base_motion, time, interaction_condition, prototype_condition):
        motion_input = torch.cat([state, base_motion], dim=-1)
        motion_feat = self.motion_projection(motion_input)
        condition = torch.cat([interaction_condition, prototype_condition], dim=-1)
        condition_feat = self.condition_projection(condition)
        time_feat = self.time_projection(time.reshape(-1, 1)).unsqueeze(1)
        feat = motion_feat + condition_feat + time_feat
        for block in self.temporal_blocks:
            feat = block(feat)
        return self.velocity_head(self.output_norm(feat))

    def sample(self, base_motion, interaction_condition, prototype_condition, steps=None):
        if self.scale_updates.item() <= 0:
            raise ValueError("RTF scales are uninitialized. Supply a trained InfoFlowTalk checkpoint "
                             "or set use_rtf=false explicitly for base motion.")
        if not torch.isfinite(self.component_scale).all() or (self.component_scale <= 0).any():
            raise ValueError("RTF requires finite, positive component scales in the checkpoint.")

        steps = self.inference_steps if steps is None else int(steps)
        if steps < 1:
            raise ValueError("Flow sampling requires at least one step.")
        length = min(
            base_motion.shape[1],
            interaction_condition.shape[1],
            prototype_condition.shape[1],
        )
        base_motion = base_motion[:, :length]
        interaction_condition = interaction_condition[:, :length]
        prototype_condition = prototype_condition[:, :length]
        state = torch.randn_like(base_motion)
        step_size = 1.0 / float(steps)
        for step_idx in range(steps):
            time = base_motion.new_full((base_motion.shape[0],), step_idx * step_size)
            state = state + step_size * self.velocity(
                state,
                base_motion,
                time,
                interaction_condition,
                prototype_condition,
            )
        return state * self._expanded_scale(base_motion)


class CrossModalTemporalEnhancer(nn.Module):
    def __init__(self, feature_dim=256):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=4, batch_first=True)
        self.temporal_lstm = nn.LSTM(
            feature_dim,
            feature_dim // 2,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
        )

    def forward(self, audio_feat, blendshape_feat, frame_gate=None):
        cross_modal_feat, _ = self.cross_attention(audio_feat, blendshape_feat, blendshape_feat)
        temporal_feat, _ = self.temporal_lstm(cross_modal_feat)
        return relative_budget_modulate(temporal_feat, frame_gate, strength=0.35)


class DualSpeakerInteractionModule(nn.Module):
    def __init__(self, feature_dim=256, num_layers=3, num_heads=4, dropout=0.5):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim * 2,
            nhead=num_heads,
            dim_feedforward=feature_dim * 8,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.interaction_encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.self_attention = nn.MultiheadAttention(
            embed_dim=feature_dim * 2,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, audio_feat1, temporal_feat, frame_gate=None):
        combined_feat = torch.cat([audio_feat1, temporal_feat], dim=-1)
        combined_feat = relative_budget_modulate(combined_feat, frame_gate, strength=0.25)
        encoded_feat = self.interaction_encoder(combined_feat)
        enhanced_feat, _ = self.self_attention(encoded_feat, encoded_feat, encoded_feat)
        return self.dropout(enhanced_feat)


class JawAdapter(nn.Module):
    """Recover short-term mouth-motion cues without replacing the speech encoder."""

    def __init__(self, audio_dim=256, out_dim=512, kernel_size=5):
        super().__init__()
        padding = kernel_size // 2
        self.input_proj = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, out_dim),
            nn.GELU(),
        )
        self.local_filter = nn.Conv1d(
            out_dim,
            out_dim,
            kernel_size=kernel_size,
            padding=padding,
            groups=out_dim,
        )
        self.pointwise = nn.Linear(out_dim, out_dim)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, audio_feat):
        feat = self.input_proj(audio_feat)
        local = self.local_filter(feat.transpose(1, 2)).transpose(1, 2)
        local = self.pointwise(F.gelu(local))
        return self.out_norm(feat + local)


class HeadAdapter(nn.Module):
    """Low-frequency memory-conditioned state for neck/head motion."""

    def __init__(self, motion_dim=256, out_dim=512, kernel_size=9):
        super().__init__()
        padding = kernel_size // 2
        self.input_proj = nn.Sequential(
            nn.LayerNorm(motion_dim),
            nn.Linear(motion_dim, out_dim),
            nn.GELU(),
        )
        self.dynamic_filter = nn.Conv1d(
            out_dim,
            out_dim,
            kernel_size=kernel_size,
            padding=padding,
            groups=out_dim,
        )
        self.pointwise = nn.Linear(out_dim, out_dim)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, temporal_feat):
        feat = self.input_proj(temporal_feat)
        dynamic = self.dynamic_filter(feat.transpose(1, 2)).transpose(1, 2)
        dynamic = self.pointwise(F.gelu(dynamic))
        return self.out_norm(feat + dynamic)


class ComponentAwareMotionSynthesis(nn.Module):
    """CMS (Eq. 5). Produce expression, jaw articulation and head pose."""

    def __init__(self, feature_dim=512, blendshape_dim=56, num_layers=1, num_heads=4, mod_factor=0.1):
        super().__init__()
        if blendshape_dim != 56:
            raise ValueError("Component-aware synthesis expects the 56D DualTalk blendshape layout.")
        layer = nn.TransformerDecoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=feature_dim * 4,
            batch_first=True,
            activation="gelu",
        )
        self.synthesis_decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.modulation_factor = mod_factor
        self.modulation_layer = nn.Linear(feature_dim, feature_dim)

        self.expression_branch = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GELU(),
            nn.Linear(feature_dim // 2, 50),
        )
        self.articulation_fusion = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
        )
        self.jaw_branch = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim // 4),
            nn.GELU(),
            nn.Linear(feature_dim // 4, 3),
        )
        self.motion_fusion = nn.Sequential(
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
        )
        self.pose_branch = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim // 4),
            nn.GELU(),
            nn.Linear(feature_dim // 4, 3),
        )

    @staticmethod
    def _soft_gate(feat, gate):
        return relative_budget_modulate(feat, gate, strength=0.30)

    def forward(self, interaction_feat, frame_gate=None, component_gates=None, articulation_feat=None, motion_feat=None):
        decoded_feat = self.synthesis_decoder(interaction_feat, interaction_feat)
        if frame_gate is not None:
            decoded_feat = self._soft_gate(decoded_feat, frame_gate)
        modulation = self.modulation_layer(decoded_feat)
        shared_feat = decoded_feat + self.modulation_factor * modulation

        component_gates = component_gates or {}
        expression_feat = self._soft_gate(shared_feat, component_gates.get("expression_budget"))

        if articulation_feat is None:
            jaw_feat = shared_feat
        else:
            jaw_feat = self.articulation_fusion(torch.cat([shared_feat, articulation_feat], dim=-1))
        jaw_feat = self._soft_gate(jaw_feat, component_gates.get("articulation_budget"))

        if motion_feat is None:
            pose_feat = shared_feat
        else:
            pose_feat = self.motion_fusion(torch.cat([shared_feat, motion_feat], dim=-1))
        pose_feat = self._soft_gate(pose_feat, component_gates.get("motion_budget"))

        expression = self.expression_branch(expression_feat)
        jaw = self.jaw_branch(jaw_feat)
        pose = self.pose_branch(pose_feat)
        return torch.cat([expression, jaw, pose], dim=-1)


class InfoFlowTalk(nn.Module):
    """Offline dyadic motion generation from two speech streams and partner motion."""

    def __init__(self, args):
        super().__init__()
        blendshape_dim = args.blendshape_dim
        feature_dim = args.feature_dim
        interaction_dim = feature_dim * 2

        self.use_aifc = _get_arg(args, "use_aifc", _get_arg(args, "use_infotok_router", True))
        self.use_mcm = _get_arg(args, "use_mcm", _get_arg(args, "use_context_memory", True))
        self.use_pia = _get_arg(args, "use_pia", _get_arg(args, "use_adaptive_tokenizer", True))
        self.use_component_budgets = _get_arg(args, "use_component_budgets", _get_arg(args, "use_component_aware_synthesis", True))
        self.use_jaw_adapter = _get_arg(args, "use_jaw_adapter", _get_arg(args, "use_articulation_adapter", True))
        self.use_head_adapter = _get_arg(args, "use_head_adapter", _get_arg(args, "use_motion_dynamics", True))
        self.use_rtf = _get_arg(args, "use_rtf", _get_arg(args, "use_residual_flow", True))

        wav2vec_name = _get_arg(args, "wav2vec_name", "facebook/wav2vec2-large-960h-lv60-self")
        self.joint_encoder = DualSpeakerJointEncoder(blendshape_dim, feature_dim, wav2vec_name)
        # Registered attribute names below are part of the checkpoint format.
        self.router = AdaptiveInformationFlowController(
            hidden_dim=_get_arg(args, "router_hidden_dim", max(64, feature_dim // 2)),
            budget_floor=_get_arg(args, "budget_floor", 0.20),
        )

        attention_heads = _get_arg(args, "attention_heads", 4)
        dropout = _get_arg(args, "dropout", 0.5)
        self.temporal_enhancer = CrossModalTemporalEnhancer(feature_dim)
        self.context_memory = MultiScaleConversationalMemory(
            feature_dim=feature_dim,
            windows=_parse_int_list(_get_arg(args, "memory_windows", "25,75,150"), [25, 75, 150]),
            memory_scale=_get_arg(args, "memory_scale", 0.35),
            causal=_get_arg(args, "causal_memory", True),
        )
        self.interaction_module = DualSpeakerInteractionModule(
            feature_dim,
            num_layers=_get_arg(args, "interaction_layers", 4),
            num_heads=attention_heads,
            dropout=dropout,
        )
        self.adaptive_tokenizer = PrototypeGuidedInteractionAdaptation(
            feature_dim=interaction_dim,
            codebook_size=_get_arg(args, "info_codebook_size", 128),
            token_mix=_get_arg(args, "info_token_mix", 0.15),
            temperature=_get_arg(args, "info_token_temperature", 0.07),
        )
        self.articulation_adapter = JawAdapter(
            audio_dim=feature_dim,
            out_dim=interaction_dim,
            kernel_size=_get_arg(args, "articulation_kernel", 5),
        )
        self.motion_dynamics_adapter = HeadAdapter(
            motion_dim=feature_dim,
            out_dim=interaction_dim,
            kernel_size=_get_arg(args, "motion_kernel", 9),
        )
        self.synthesis_module = ComponentAwareMotionSynthesis(
            interaction_dim,
            blendshape_dim,
            num_layers=_get_arg(args, "synthesis_layers", 2),
            num_heads=attention_heads,
            mod_factor=_get_arg(args, "modulation_factor", 0.1),
        )
        self.dyadic_innovation_flow = ResidualTrajectoryFlow(
            feature_dim=interaction_dim,
            motion_dim=blendshape_dim,
            hidden_dim=_get_arg(args, "flow_hidden_dim", 256),
            num_layers=_get_arg(args, "flow_layers", 4),
            kernel_size=_get_arg(args, "flow_kernel_size", 5),
            inference_steps=_get_arg(args, "flow_steps", 4),
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Earlier exports contain these three tensors that never enter inference.
        # Accept only their known shapes. PyTorch still checks all active weights.
        hidden = self.joint_encoder.audio_encoder1.config.hidden_size
        legacy = {
            "router.mix_logits": (5,),
            "joint_encoder.audio_encoder1.masked_spec_embed": (hidden,),
            "joint_encoder.audio_encoder2.masked_spec_embed": (hidden,),
        }
        for name, shape in legacy.items():
            key = prefix + name
            if key in state_dict:
                tensor = state_dict[key]
                if torch.is_tensor(tensor) and tuple(tensor.shape) == shape:
                    del state_dict[key]
                else:
                    error_msgs.append("Unexpected legacy tensor shape for " + key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(
        self,
        audio1,
        audio2,
        blendshape,
        target_motion=None,
        return_aux=False,
        sample_residual=None,
        flow_steps=None,
    ):
        if self.training:
            raise RuntimeError("This inference-only model requires model.eval() before prediction.")
        if target_motion is not None:
            raise ValueError("Target GT motion is not an inference input.")
        audio_feat1, audio_feat2, blendshape_feat = self.joint_encoder(audio1, audio2, blendshape)

        aux = {}
        component_gates = None
        if self.use_aifc:
            budgets, aux = self.router(audio_feat1, audio_feat2, blendshape_feat)
            temporal_gate = budgets["temporal_budget"]
            interaction_gate = budgets["interaction_budget"]
            synthesis_gate = budgets["synthesis_budget"]
            if self.use_component_budgets:
                component_gates = {
                    "expression_budget": budgets["expression_budget"],
                    "articulation_budget": budgets["articulation_budget"],
                    "motion_budget": budgets["motion_budget"],
                }
        else:
            temporal_gate = interaction_gate = synthesis_gate = None

        temporal_feat = self.temporal_enhancer(audio_feat2, blendshape_feat, temporal_gate)
        memory_aux = {}
        if self.use_mcm:
            memory_gate = component_gates["motion_budget"] if component_gates is not None else temporal_gate
            temporal_feat, memory_aux = self.context_memory(temporal_feat, blendshape_feat, memory_gate)
        interaction_feat = self.interaction_module(audio_feat1, temporal_feat, interaction_gate)
        articulation_feat = self.articulation_adapter(audio_feat1) if self.use_jaw_adapter else None
        motion_feat = self.motion_dynamics_adapter(temporal_feat) if self.use_head_adapter else None

        prototype_aux = {}
        prototype_condition = interaction_feat
        if self.use_pia:
            prototype_gate = synthesis_gate
            interaction_feat, prototype_aux, prototype_condition = self.adaptive_tokenizer(
                interaction_feat,
                prototype_gate,
                return_token=True,
            )
        base_output = self.synthesis_module(
            interaction_feat,
            synthesis_gate,
            component_gates,
            articulation_feat,
            motion_feat,
        )

        flow_aux = {}
        if sample_residual is None:
            sample_residual = not self.training
        if self.use_rtf and sample_residual:
            residual = self.dyadic_innovation_flow.sample(
                base_output.detach(),
                interaction_feat.detach(),
                prototype_condition.detach(),
                steps=flow_steps,
            )
            blendshape_output = base_output + residual
            flow_aux["flow_sample_rms"] = residual.pow(2).mean().sqrt()
        else:
            blendshape_output = base_output

        if not return_aux:
            return blendshape_output

        aux.update(prototype_aux)
        aux.update(memory_aux)
        aux.update(flow_aux)
        return blendshape_output, aux
