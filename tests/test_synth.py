import numpy as np

from brandblur.synth import SynthConfig, generate, make_logo

CFG = SynthConfig(width=320, height=240, seed=7)


def logos() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {name: make_logo(name, rng) for name in ("VELTRA", "KORVO")}


def test_generate_is_deterministic() -> None:
    a = next(generate(logos(), CFG, 1))
    b = next(generate(logos(), CFG, 1))
    assert np.array_equal(a.frame, b.frame)


def test_generate_streams_valid_samples() -> None:
    samples = list(generate(logos(), CFG, 5))
    assert len(samples) == 5
    for s in samples:
        assert s.frame.shape == (240, 320, 3)
        assert s.frame.dtype == np.uint8
        lo, hi = CFG.logos_per_frame
        assert lo <= len(s.truths) <= hi
        for t in s.truths:
            assert t.quad.shape == (4, 2)
            assert t.brand in {"VELTRA", "KORVO"}
