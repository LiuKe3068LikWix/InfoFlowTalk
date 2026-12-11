# coding=utf-8
# Copyright 2021 The Fairseq Authors and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Wav2Vec2 for unpadded InfoFlowTalk inference.

Adapted from Hugging Face Transformers and the FaceFormer alignment approach.
This version aligns convolutional features to an explicit motion length, skips
training-only masking and omits the CTC head. See THIRD_PARTY_NOTICES.txt in this directory.
"""

import torch.nn.functional as F
from transformers import Wav2Vec2Model as HFWav2Vec2Model


class Wav2Vec2Model(HFWav2Vec2Model):
    def forward(self, input_values, *, frame_num):
        """Interpolate before feature projection, matching the training wrapper."""
        # Follow the same attention implementation used for the reference run.
        self.config.output_attentions = True
        features = self.feature_extractor(input_values)
        aligned = F.interpolate(features, size=frame_num, mode="linear", align_corners=True)
        hidden = self.feature_projection(aligned.transpose(1, 2))[0]
        return self.encoder(
            hidden, attention_mask=None, output_attentions=True,
            output_hidden_states=self.config.output_hidden_states, return_dict=True,
        )
