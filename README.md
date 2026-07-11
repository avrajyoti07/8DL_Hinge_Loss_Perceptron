# Hinge Loss Perceptron — Margin-Based Perceptron From Scratch

🔗 **Repo:** [github.com/avrajyoti07/8DL_Hinge_Loss_Perceptron](https://github.com/avrajyoti07/8DL_Hinge_Loss_Perceptron)

Another from-scratch perceptron implementation — but this time the weight update is derived from **hinge loss** (the same loss function that underlies SVMs), rather than the step-function error used in the earlier [Perceptron Trick](https://github.com/avrajyoti07/7DL_Perceptron_Trick) project. This is the eighth project in my Deep Learning starter phase, exploring a second, loss-driven way to arrive at the same basic algorithm.

## What's in this repo

| File | Description |
|---|---|
| `3Hinge_Loss_Perceptron.ipynb` | Main notebook — synthetic data, hinge-loss-based perceptron training, and decision boundary visualization |
| `README.md` | You're here |

## Dataset

Synthetic data generated with `sklearn.datasets.make_classification`:

- 100 samples, 2 features, 2 classes, 1 cluster per class
- `class_sep=15` — pushed even further apart than in the Perceptron Trick project, for a very cleanly separable dataset

## What the notebook does

1. **Generate the data** — `make_classification` with high class separation
2. **Inspect and visualize** — check `X`/`y` shapes, then scatter-plot the two classes
3. **Train a hinge-loss-style perceptron**:
   - Initialize `w1 = w2 = b = 1`
   - Run 1000 full passes over all 100 samples (not just random single-sample picks)
   - For each sample, compute `z = w1·x1 + w2·x2 + b`
   - If `z * y[i] < 0` (the hinge loss condition for misclassification), update: `w1 += lr·y[i]·x1`, `w2 += lr·y[i]·x2`, `b += lr·y[i]`
4. **Extract the learned parameters** — `b ≈ 1.30` (plus `w1`, `w2`)
5. **Convert to a plottable line** — `m = -w1/w2`, `c = -b/w2` → `m ≈ -4.53`, `c ≈ -5.85`
6. **Plot the resulting decision boundary** over the scattered data

## Concepts covered

- **Hinge loss**: `L = max(0, -y·(w·x + b))` — the same loss function used to train linear SVMs, and its connection to margin-based classification
- Deriving a weight update rule directly from a loss function's gradient, rather than from a step-function prediction error (contrast with the [Perceptron Trick](https://github.com/avrajyoti07/7DL_Perceptron_Trick) project's `weights += lr·(y_true − y_pred)·x` rule)
- Full-pass (multiple epochs over the whole dataset) training, versus picking one random sample per iteration
- Margin-based classification: a point only counts as "correctly classified" once `y·(w·x + b)` is positive

## Tech stack

- Python 3
- `numpy`
- `matplotlib`
- `scikit-learn` (used only for `make_classification` to generate the dataset)

## Getting started

**1. Clone the repo**
```bash
git clone https://github.com/avrajyoti07/8DL_Hinge_Loss_Perceptron.git
cd 8DL_Hinge_Loss_Perceptron
```

**2. Install dependencies**
```bash
pip install numpy matplotlib scikit-learn
```

**3. Run the notebook**
```bash
jupyter notebook 3Hinge_Loss_Perceptron.ipynb
```
Run all cells top to bottom. `make_classification` uses randomness, so results may vary slightly across runs unless the same `random_state` is used.

## Results

Learned parameters: `w1`, `w2`, `b ≈ 1.30` → decision boundary line `m ≈ -4.53`, `c ≈ -5.85`, separating the two classes as shown in the final plot.

## A note on a subtlety worth knowing

The `z * y[i] < 0` misclassification check is the correct hinge loss condition when labels are encoded as `{-1, +1}` — but `make_classification` returns labels as `{0, 1}` here. Since `z * 0` is always `0` (never `< 0`), samples labeled `0` never trigger a weight update at all; only samples labeled `1` actually drive training. Because the classes are separated so widely (`class_sep=15`), the resulting line still looks like a reasonable boundary in the plot, but technically only half the dataset is doing any work. Remapping labels before training (e.g. `y = np.where(y == 0, -1, 1)`) would let every point participate the way the hinge loss math intends.

## Next steps

- [ ] Remap labels to `{-1, +1}` and re-run to see whether the decision boundary changes
- [ ] Count how many samples actually trigger an update per epoch, to see how "one-sided" this version of training really is
- [ ] Compare this line against the [Perceptron Trick](https://github.com/avrajyoti07/7DL_Perceptron_Trick) project's line on similar data
- [ ] Move from a hard `< 0` threshold to a soft margin (`y·(w·x+b) < 1`) to step toward an SVM-style classifier

## Related projects in this series

- [1. Perceptron Demo](https://github.com/avrajyoti07/1DL_Perceptron_demo)
- [2. Hand Digits Classification](https://github.com/avrajyoti07/2DL_Hand_Digits_Classification)
- [3. Activation Functions](https://github.com/avrajyoti07/3DL_Activation_Function)
- [4. Matrix Basics](https://github.com/avrajyoti07/4DL_Matrix_Basics)
- [5. Loss & Cost Functions](https://github.com/avrajyoti07/5DL_Loss_-_Cost_Function)
- [6. Gradient Descent](https://github.com/avrajyoti07/6DL_Gradient_Discent)
- [7. Perceptron Trick](https://github.com/avrajyoti07/7DL_Perceptron_Trick)

## Author

Built by [avrajyoti07](https://github.com/avrajyoti07) as part of a Deep Learning learning journey.
Feel free to fork, star, or open an issue if you spot something to improve!

## License

This project is open source under the [MIT License](LICENSE).
