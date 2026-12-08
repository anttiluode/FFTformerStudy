# FFTformerStudy

Can a fixed-size state carry a detail until a later cue requests it? This CPU probe tests the memory proposed for that job. It uses synthetic cues and payloads, with no training or model download.

```bash
python -m pip install numpy
python staging_probe.py
```

The probe writes a target key and payload, then reads them at a cue 5, 30, or 200 steps later. Intervening steps are either filler with no writes or writes to independently sampled distractor keys. In the edit conditions the target is corrected halfway through. The supplied query is the target key. There are 16 possible payloads, so chance is 6.25%. Each memory has 1,024 real state entries. The phase buffer uses 512 complex entries, and the matrix uses 64 key coordinates by 16 value coordinates. This matches stored entries, not the encoders, compute or effective capacity. A tied readout splits its credit equally among the tied labels.

## The overwrite problem

Unit-magnitude phase keys bind and unbind a single value exactly. Each mismatched key also preserves the full norm of its value. Superposition can make the interference score small on a particular candidate without making the decoded vector clean. The probe reports both classification accuracy and cosine to the full target payload for additive phase binding.

With a unit-magnitude key \(k\), the proposed phase delta rule reduces to

\[
M' = \gamma M + \beta k \odot (\widehat v - \overline k \odot M)
   = (\gamma-\beta)M + \beta k\odot\widehat v.
\]

At \(\gamma=\beta=1\) this replaces the entire state. Every key acts on all Fourier coordinates. Reducing the write strength merely changes how much of the whole buffer survives.

A rank-one update has a different property. For a real matrix \(S\), unit key \(k\), and payload \(v\), take

\[
S' = S + \beta k(v - S^\top k)^\top, \qquad \operatorname{read}(q)=S'^\top q.
\]

The correction to another query is proportional to \(k^\top q\). It vanishes for an orthogonal query. Related keys still interfere. This is the ordinary delta-rule family, included as a control for what selective erasure buys.

## CPU results

Seed 7, 512 trials per row. The three systems scored 100% after 200 filler steps with no writes. With a target edit and no competing writes the additive phase memory ties the old and new labels, scoring 50%. Both update methods score 100% in that isolated case.

| Competing writes | Phase addition | Phase delta | Matrix delta | Full phase payload cosine |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 100.0% | 7.4% | 100.0% | 0.410 |
| 30 | 100.0% | 6.8% | 94.1% | 0.181 |
| 200 | 65.6% | 4.1% | 8.8% | 0.073 |

With a target edit and 30 competing writes, accuracy was 48.4% / 7.2% / 99.4%, respectively. With 200 it was 44.1% / 6.1% / 22.7%. Corrections also refresh recency. The two fixed-size memories make different tradeoffs: addition preserves a noisy trace for many writes, while the matrix can replace a binding more cleanly at moderate load.

## A hybrid worth testing

Keep the Sigh-style filter for an ordinary **causal convolution** over token time. A fixed frequency multiplier can implement this by FFT with zero padding, or a small bank of real or complex recurrences can implement a streaming approximation. Have a separate keyed memory carry details, with a learned gate deciding when a token deserves a write. Let the current context query that memory. This puts timing in the cue, and puts decay in the write or retention rule. An input-dependent state-space clock is a way to control retention, with no implication that every delayed read has a low temporal frequency.

The probe uses supplied keys, oracle knowledge of which tokens write, and a fixed candidate codebook. It measures recall and overwrite under interference. It does not show that a model learns semantic cues, beats attention at its task, or runs faster end to end. Constant state here means constant in sequence length for fixed feature widths. More slots, or a small sparse exact memory, are possible ways to trade state size against interference.

Related starting points are [Plate's Holographic Reduced Representations](https://pubmed.ncbi.nlm.nih.gov/18263348/) and [Gated Delta Networks](https://arxiv.org/abs/2412.06464).
