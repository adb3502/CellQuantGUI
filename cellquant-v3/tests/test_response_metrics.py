"""Stimulus-locked single-cell response metrics.

Generic for any reporter: a stimulus (agonist addition) at a known frame,
and per cell: did it respond, how fast, how big, how long, how many peaks.
Each test uses a synthetic trace whose true answer is known by construction.
"""
import math

import numpy as np
import pytest

from cellquant.core.quantification.temporal import (
    TemporalConfig,
    response_metrics,
    summarize_trace,
)

N = 120
STIM = 20
F0 = 100.0


def _flat(noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return F0 + rng.normal(0, noise, N) if noise else np.full(N, F0)


def _cfg(**kw):
    base = dict(baseline_mode="stim_frame", stim_frame=STIM, interval_s=0.5)
    base.update(kw)
    return TemporalConfig(**base)


def _pulse(trace, start, width, amp):
    out = trace.copy()
    out[start:start + width] += amp * F0
    return out


def test_pure_noise_is_not_a_responder():
    m = response_metrics(_flat(noise=1.0), _cfg())
    assert m.is_responder is False
    assert m.latency_frames is None
    assert m.fwhm_frames is None
    assert m.n_oscillations == 0


def test_latency_is_measured_from_the_stimulus_not_frame_zero():
    tr = _pulse(_flat(noise=0.5), STIM + 8, 15, 1.0)
    m = response_metrics(tr, _cfg())
    assert m.is_responder is True
    assert m.onset_frame == STIM + 8
    assert m.latency_frames == 8
    assert m.latency_s == pytest.approx(4.0)


def test_amplitude_is_peak_dff_after_stimulus():
    tr = _pulse(_flat(), STIM + 5, 10, 0.8)
    m = response_metrics(tr, _cfg())
    assert m.amplitude == pytest.approx(0.8)
    assert m.peak_frame == STIM + 5
    assert m.time_to_peak_frames == 5


def test_pre_stimulus_activity_does_not_make_a_responder():
    # A spontaneous transient BEFORE the agonist is not a response to it.
    tr = _pulse(_flat(noise=0.5), 3, 8, 1.0)
    m = response_metrics(tr, _cfg(stim_frame=40))
    assert m.is_responder is False


def test_fwhm_of_a_square_pulse_is_its_width():
    tr = _pulse(_flat(), STIM + 10, 12, 1.0)
    m = response_metrics(tr, _cfg())
    assert m.fwhm_frames == pytest.approx(12.0)
    assert m.fwhm_s == pytest.approx(6.0)
    assert m.duration_truncated is False


def test_fwhm_interpolates_a_triangular_peak():
    tr = _flat()
    # rises 0 -> 1 over 10 frames, falls back over 10: half-max width = 10
    ramp = np.concatenate([np.linspace(0, 1, 11), np.linspace(1, 0, 11)[1:]])
    tr[STIM + 5:STIM + 5 + len(ramp)] += ramp * F0
    m = response_metrics(tr, _cfg())
    assert m.fwhm_frames == pytest.approx(10.0, abs=0.01)


def test_response_starting_on_the_stimulus_frame_is_not_truncated():
    # The rising half-max crossing lies between the last baseline frame and
    # the stimulus frame; it must be found, not cut off at the stimulus.
    tr = _pulse(_flat(), STIM, 12, 1.0)
    m = response_metrics(tr, _cfg())
    assert m.latency_frames == 0
    assert m.duration_truncated is False
    assert m.fwhm_frames == pytest.approx(12.0)


def test_response_still_high_at_the_end_is_flagged_truncated():
    tr = _flat()
    tr[STIM + 10:] += F0  # never comes back down
    m = response_metrics(tr, _cfg())
    assert m.is_responder is True
    assert m.duration_truncated is True


def test_time_above_threshold_counts_suprathreshold_frames():
    tr = _pulse(_pulse(_flat(), STIM + 5, 6, 1.0), STIM + 40, 4, 1.0)
    m = response_metrics(tr, _cfg())
    assert m.time_above_frames == 10
    assert m.time_above_s == pytest.approx(5.0)


def test_counts_oscillations_and_their_frequency():
    tr = _flat(noise=0.3)
    starts = [STIM + 5, STIM + 25, STIM + 45, STIM + 65]  # every 20 frames
    for s in starts:
        tr = _pulse(tr, s, 5, 1.0)
    m = response_metrics(tr, _cfg())
    assert m.n_oscillations == 4
    assert m.mean_interpeak_frames == pytest.approx(20.0)
    assert m.mean_interpeak_s == pytest.approx(10.0)
    # 4 peaks over the 100 post-stimulus frames = 50 s -> 4.8 per minute
    assert m.oscillation_freq_per_min == pytest.approx(4 / 50 * 60)


def test_single_peak_has_no_interpeak_interval():
    m = response_metrics(_pulse(_flat(), STIM + 5, 10, 1.0), _cfg())
    assert m.n_oscillations == 1
    assert m.mean_interpeak_frames is None


def test_time_fields_are_none_without_an_interval():
    m = response_metrics(_pulse(_flat(), STIM + 5, 10, 1.0), _cfg(interval_s=None))
    assert m.latency_frames == 5
    assert m.latency_s is None
    assert m.fwhm_s is None
    assert m.oscillation_freq_per_min is None


def test_without_a_stimulus_frame_the_baseline_end_is_the_stimulus():
    cfg = TemporalConfig(baseline_mode="fraction", baseline_fraction=0.1)
    tr = _pulse(_flat(), 30, 10, 1.0)
    m = response_metrics(tr, cfg)
    assert m.stimulus_frame == 12
    assert m.latency_frames == 18


def test_auto_baseline_without_stimulus_has_no_latency():
    # Auto mode finds each cell's own onset, so "latency" would always be ~0.
    cfg = TemporalConfig(baseline_mode="auto")
    m = response_metrics(_pulse(_flat(noise=0.5), 40, 10, 1.0), cfg)
    assert m.latency_frames is None


def test_nan_trace_is_not_a_responder():
    m = response_metrics(np.full(N, np.nan), _cfg())
    assert m.is_responder is False
    assert math.isnan(m.amplitude)


def test_summarize_trace_carries_the_response_metrics():
    s = summarize_trace(_pulse(_flat(), STIM + 8, 10, 1.0), _cfg())
    assert s.response.is_responder is True
    assert s.response.latency_frames == 8
