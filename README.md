# Sihti Surfer

Open index.html alongside data.js. No network or GPU needed for viewing.

Click Checkerboard and compare Weight and Brightness, then the periods after heavy and dark. Positions 36 and 49 have opposite parity. At the final layer the heavy minus dark logit differences are +2.687 and −17.352 before filtering, +11.334 and −11.334 at the Nyquist limit. Positions 38 and 51 give exactly the same filtered pair to displayed precision. Pure Nyquist yields one vector multiplied by alternating signs. This control demonstrates a misleading apparent success on one passage.

## Method

Qwen3-1.7B, float32 eager inference. Run capture.py with a local model snapshot path on a CUDA machine with torch, transformers, accelerate and numpy. Create ../../work first for scratch arrays. Capture the embedding and all 28 block outputs before final normalization. For each matrix X (60 positions by 2048 channels), apply circular Fourier gains cos²(πk/60) or sin²(πk/60) raised to successive pass counts 1, 2, 4, …, 32768. The Python check saves successive differences in memory and adds them back in reverse. The viewer synthesizes any fraction of the cumulative difference via linearity. Solo and zoom use rectangular frequency masks. Depth switches snapshots independently.

The browser stores G = XXᵀ/2048, P = X times the transposed shortlist output weights with RMSNorm gains folded in, and spectral energy. For filter row w, scores are wP / sqrt(wGwᵀ + epsilon). This compact export supports these measurements, not arbitrary recovery of all hidden channels. Labels are decoded vocabulary entries. The shortlist includes the original final top two at every position plus fixed comparison words. Scores at earlier layers are logit lens estimates. Filtering can use future tokens and wraps at the boundaries. No filtered state is fed back into Qwen.
