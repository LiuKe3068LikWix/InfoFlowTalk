"""Reference timing for 16 kHz audio and 25 FPS motion."""

import math

SAMPLE_RATE = 16000
MOTION_FPS = 25


def aligned_length(target_samples, partner_samples, motion_frames):
    # Preserve the evaluation script's operation order. Integer division
    # would alter some boundary lengths and subsequent random flow draws.
    frames = min(motion_frames, int(min(target_samples, partner_samples) / SAMPLE_RATE * MOTION_FPS))
    return frames, int(frames / MOTION_FPS * SAMPLE_RATE)


def encoder_length(samples):
    # The reference interpolates before cropping to the common motion length.
    return math.ceil(samples / SAMPLE_RATE * MOTION_FPS)
