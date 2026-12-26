# Quantization in pictures

Notes to myself, because I keep forgetting the core idea. All pictures are drawn from this
project's real weights by `scripts/make_figures.py`.

## 1. A model is a long list of numbers

Qwen3-1.7B is 1.7 billion numbers ("weights"). Each one is stored with 16 bits, so the file
is 3.45 GB. Quantization means: store each number with fewer bits.

Fewer bits means fewer values you can write down. With 4 bits you get 16 possible values
("slots"). With 2 bits you get 4. Every weight has to move to the nearest slot.

![16 real weights snapping to 16 slots and to 4 slots](img/snap.png)

Black dots are 16 real weights. Red dots are what gets stored. At 4 bits each weight barely
moves. At 2 bits, weights that were different end up as the same number.

## 2. The scale: where the slots sit

The slots are not fixed. The weights are cut into small blocks, and each block gets its own
ruler: a starting point (offset) and a step size (scale). What's stored per weight is only
the slot number.

    weight ≈ offset + scale × slot number

Five of the weights from the picture:

| real weight | 4-bit slot | stored as | 2-bit slot | stored as |
|---|---|---|---|---|
| -0.00806 | 6 | -0.00737 | 1 | -0.00938 |
| -0.00687 | 6 | -0.00737 | 1 | -0.00938 |
| -0.00677 | 6 | -0.00737 | 1 | -0.00938 |
| +0.01050 | 15 | +0.01068 | 3 | +0.01068 |
| -0.01941 | 0 | -0.01941 | 0 | -0.01941 |

4-bit ruler: offset -0.01941, scale 0.00201. 2-bit ruler: same offset, scale 0.01003.
The step is five times bigger, so the rounding is five times rougher.

(This is the simplest version. llama.cpp's K-quants pick the ruler more carefully, and the
importance matrix tells them which weights matter most when they pick it.)

## 3. The error doubles with every bit you drop

![rounding error at 8, 6, 4, 3 and 2 bits](img/error.png)

Same layer, same simple rounding. At 4 bits the weights move by about 7%. At 2 bits, 33%.
A model can absorb a few percent of noise. It can't absorb a third.

## 4. What that did to my model

![exact match at 16, 4, 3 and 2 bits](img/score.png)

4-bit costs nothing. 3-bit loses a third of the correct notes. Plain 2-bit gets zero. The
importance matrix (smarter choice of ruler, same file size) brings 2-bit back to 35%.

## Bonus: "2-bit" is not all 2-bit

![what the Q2_K file is made of](img/inside_q2k.png)

llama.cpp's Q2_K keeps the word table at 6 bits and some layers at 3. Only 37% of the file
is really 2-bit, and the whole thing averages 3.6 bits per weight.

## Which part minds the most

![one part at 2-bit, the rest at 4-bit](img/ablation.png)

Keep everything at 4 bits, push one part down to 2. The small attention v/output part
loses the most per MB saved. The word table loses the least.

So I gave the word table fewer bits and the fragile parts more, at the same file size:

![same size, different recipe](img/mix.png)

## Speed

Smaller weights are faster on a laptop, not slower. The slow part of running a model is
reading weights from memory, and a 1 GB file is less to read than a 3.5 GB file. Here:
16-bit 23 tokens/s, 4-bit 57 tokens/s.
