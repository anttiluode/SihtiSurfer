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

## Sihti Attention · causal follow-up

Open [attention.html](attention.html) locally. This standalone viewer includes all data. The experiment changes the residual stream after block 5 of Qwen3-1.7B, leaving attention weights and the causal mask intact. There is no answer in the input. Each of 12 templates appears with and without a leading “Now ”, giving opposite final position parity. They are related prompts about one word, not independent samples of language.

For each matched pair only the cue token (weight or brightness) changes. A point counts if heavy outranks dark for weight AND dark outranks heavy for brightness. These are forced choices, not generated answers. Clean gets 23/24.

| Positions replaced by their paired mean | Never returned | Return after 5 | 10 | 15 | 19 |
|---|---:|---:|---:|---:|---:|
| Final only |23|23|23|23|23|
| Cue only |0|23|0|0|0|
| All after cue |8|23|15|13|9|
| All |0|23|0|0|0|

After matching the final state, the difference at that position is zero by construction. It reappears one block later. At block 19 the mean cosine between the intervention and clean weight-minus-brightness state differences is 0.993. The final successful pairs are exactly the same as clean. Earlier positions provide a route for rebuilding the distinction. Matching every position removes that route by construction. The pair mean is an experimental intervention using two runs, not a single-stream deployment algorithm.

For the causal filters let A2 and A8 be trailing means including the current position, padded with the first state on the left. We separately subtract X−A2, A2−A8 or A8 from X. Each subtraction gives 2/24 without return. These components overlap spectrally and change hidden-state scale and token identity. No matched-damage control establishes a specific semantic frequency. A raw saved difference from block 5 may be poorly scaled or oriented later. Failed late addition cannot establish permanent loss. Intermediate logit margins use the final RMSNorm and unembedding, not an independently trained decoder.

Run `python attention.py /path/to/local/Qwen3-1.7B` using the same CUDA dependencies as capture.py, then `python build_attention.py`. The latter checks the 24 × 57 × 23 traces and embeds attention.json in the viewer. Trace fields are weight margin, brightness margin, Euclidean separation and cosine against the clean difference. Zero-length cosine is stored as zero. Blocks are zero-based. The follow-up cue and suffix conditions were added after seeing final-position and all-position results.
