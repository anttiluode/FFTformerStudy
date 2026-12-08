"""CPU probe of phase binding and selective writes under a fixed state budget."""

import argparse

import numpy as np


LABELS = 16
PHASE_WIDTH = 512
KEY_WIDTH = 64
GAPS = (5, 30, 200)


def phase_keys(rng, shape):
    angles = rng.uniform(-np.pi, np.pi, shape).astype(np.float32)
    return np.exp(1j * angles)


def unit_keys(rng, shape):
    keys = rng.standard_normal(shape, dtype=np.float32)
    return keys / np.linalg.norm(keys, axis=-1, keepdims=True)


def phase_delta(memory, key, value, beta=1.0, gamma=1.0):
    """The proposed phase update, simplified using key * conj(key) = 1."""
    return (gamma - beta) * memory + beta * key * value


def matrix_write(memory, key, value):
    """Correct the prediction for a unit key with a rank-one update."""
    prediction = np.einsum("bk,bkv->bv", key, memory)
    memory += key[:, :, None] * (value - prediction)[:, None, :]


def matrix_read(memory, key):
    return np.einsum("bk,bkv->bv", key, memory)


def check_identities():
    rng = np.random.default_rng(42)
    first, second = phase_keys(rng, (2, PHASE_WIDTH))
    payload = np.fft.fft(rng.standard_normal((2, PHASE_WIDTH)), norm="ortho")
    one = first * payload[0]
    both = one + second * payload[1]
    np.testing.assert_allclose(first.conj() * one, payload[0], atol=1e-6)
    np.testing.assert_allclose(
        np.linalg.norm(first.conj() * both - payload[0]), np.linalg.norm(payload[1]), rtol=1e-6
    )
    np.testing.assert_allclose(phase_delta(both, first, payload[0]), one, atol=1e-6)

    eye = np.eye(2)[None, :, :]
    memory = np.zeros_like(eye)
    matrix_write(memory, eye[:, 0], eye[:, 0])
    matrix_write(memory, eye[:, 1], eye[:, 1])
    matrix_write(memory, eye[:, 0], eye[:, 1])
    np.testing.assert_allclose(matrix_read(memory, eye[:, 0]), eye[:, 1])
    np.testing.assert_allclose(matrix_read(memory, eye[:, 1]), eye[:, 1])


def trial(rng, trials, gap, writes, correct):
    """Read a target property at the cue after filler or competing writes."""
    shape = (trials, PHASE_WIDTH)
    templates, _ = np.linalg.qr(rng.standard_normal((PHASE_WIDTH, LABELS)))
    templates = np.fft.fft(templates.T, norm="ortho").astype(np.complex64)
    phase_target = phase_keys(rng, shape)
    matrix_target = unit_keys(rng, (trials, KEY_WIDTH))
    labels = rng.integers(LABELS, size=trials)
    corrected = (labels + rng.integers(1, LABELS, size=trials)) % LABELS
    values = np.eye(LABELS, dtype=np.float32)

    phase_add = phase_target * templates[labels]
    phase_overwrite = phase_add.copy()
    matrix = np.zeros((trials, KEY_WIDTH, LABELS), dtype=np.float32)
    matrix_write(matrix, matrix_target, values[labels])

    for step in range(gap):
        if correct and step == gap // 2:
            phase_add += phase_target * templates[corrected]
            phase_overwrite = phase_delta(phase_overwrite, phase_target, templates[corrected])
            matrix_write(matrix, matrix_target, values[corrected])
            labels = corrected
        if writes:
            distractors = rng.integers(LABELS, size=trials)
            phase = phase_keys(rng, shape)
            phase_add += phase * templates[distractors]
            phase_overwrite = phase_delta(phase_overwrite, phase, templates[distractors])
            matrix_write(matrix, unit_keys(rng, matrix_target.shape), values[distractors])

    def phase_scores(memory):
        # Parseval: dot products after inverse FFT equal these frequency-space dot products.
        unbound = phase_target.conj() * memory
        return (unbound @ templates.conj().T).real

    def accuracy(scores):
        best = scores.max(axis=1, keepdims=True)
        # Give tied labels equal credit, including an old/new tie after additive writes.
        winners = np.isclose(scores, best, rtol=1e-5, atol=1e-6)
        return np.mean(winners[np.arange(trials), labels] / winners.sum(axis=1))

    raw = phase_target.conj() * phase_add
    cosine = np.sum((raw * templates[labels].conj()).real, axis=1) / np.linalg.norm(raw, axis=1)
    return (
        accuracy(phase_scores(phase_add)),
        accuracy(phase_scores(phase_overwrite)),
        accuracy(matrix_read(matrix, matrix_target)),
        float(np.mean(cosine)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=512, help="independent trials per condition")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    check_identities()
    rng = np.random.default_rng(args.seed)
    print(f"{args.trials} trials per row, {LABELS} labels, {100 / LABELS:.2f}% chance")
    print("Each trial uses 1024 real state entries for each method.")
    print("condition         gap   phase add   phase delta   matrix delta   phase add cosine")
    for name, writes, correct in (
        ("filler only", False, False),
        ("filler + edit", False, True),
        ("writes", True, False),
        ("writes + edit", True, True),
    ):
        for gap in GAPS:
            add, phase, matrix, cos = trial(rng, args.trials, gap, writes, correct)
            print(f"{name:16} {gap:4} {add:11.1%} {phase:13.1%} {matrix:14.1%} {cos:18.3f}")


if __name__ == "__main__":
    main()
