# Sihti Surfer

An interactive frequency lens for one passage through Qwen3-1.7B. Explore all 28 blocks, isolate frequencies across token positions, and see how a checkerboard can imitate a distinction between meanings.

[Download the repository](https://github.com/anttiluode/SihtiSurfer/archive/refs/heads/main.zip), extract it, and open **index.html** with **data.js** in the same folder. No network or GPU needed for viewing.

## The parity trap

Click Checkerboard and compare Weight and Brightness, then the periods after heavy and dark. Positions 36 and 49 have opposite parity. At the final layer the heavy minus dark logit differences are +2.687 and −17.352 before filtering, +11.334 and −11.334 at the Nyquist limit. Positions 38 and 51 give exactly the same filtered pair to displayed precision. Pure Nyquist yields one vector multiplied by alternating signs. This control demonstrates a misleading apparent success on one passage.

## What did the model recover?

The viewer returns differences that we saved. For any sequence of states, adding all successive differences to the last state gives the first one back. The maximum absolute error of 2.3 × 10⁻¹³ checks the implementation. It tells us nothing about whether Qwen could recover missing information unaided.

A follow-up experiment would filter only the prefix available at each position, then run the remaining blocks with the differences withheld. Compare clean, filtered and restored runs on held-out examples with both even and odd answer positions. Measure whether the original answer preference returns before any saved difference is reintroduced.

## Method

Qwen3-1.7B, float32 eager inference. Run capture.py with a local model snapshot path on a CUDA machine with torch, transformers, accelerate and numpy. Capture the embedding and all 28 block outputs before final normalization. For each matrix X (60 positions by 2048 channels), apply circular Fourier gains cos²(πk/60) or sin²(πk/60) raised to successive pass counts 1, 2, 4, …, 32768. The Python check saves successive differences in memory and adds them back in reverse. The viewer synthesizes any fraction of the cumulative difference via linearity. Solo and zoom use rectangular frequency masks. Depth switches snapshots independently.

The browser stores G = XXᵀ/2048, P = X times the transposed shortlist output weights with RMSNorm gains folded in, and spectral energy. For filter row w, scores are wP / sqrt(wGwᵀ + epsilon). This compact export supports these measurements, not arbitrary recovery of all hidden channels. Labels are decoded vocabulary entries. The shortlist includes the original final top two at every position plus fixed comparison words. Scores at earlier layers are logit lens estimates. Filtering can use future tokens and wraps at the boundaries. No filtered state is fed back into Qwen.
