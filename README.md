# Recognizing letters with nearest neighbors

How many examples does a classifier need to recognize a letter? In this machine learning course project I compared a nearest-neighbor classifier with an experiment that selects a smaller set of representative examples.

## What the model got wrong

In one [saved set of 4,000 predictions](Figures%20and%20Tables/Mislabels%20on%20Test.csv), the model identified **3,745 letters correctly (93.6%)**. It read K as H 15 times, and P as F 11 times. F was also mistaken for P 7 times.

The original notebooks sample training data and split it into groups. Different runs can give different results. The numbers above describe the saved prediction file only.

## Explore the experiments

- [Nearest neighbors](kNN%20implementation.ipynb) looks at two questions. How does the number of neighbors affect errors? What happens when the training sample grows?
- [Prototype selection](boosting%20implementation.ipynb) tries out candidate examples and uses training error to choose which ones to keep.
- [Final report](Final%20Report.pdf) · [Presentation](Presentation.pptx) · [Charts and results](Figures%20and%20Tables)

## Check the saved result

Run this from the repository root with Python 3. It only reads the predictions and needs no additional packages.

```python
import csv
from collections import Counter

with open("Figures and Tables/Mislabels on Test.csv", newline="") as file:
    rows = list(csv.DictReader(file))

errors = Counter(
    (row["Label"], row["Prediction"])
    for row in rows if row["Label"] != row["Prediction"]
)
correct = len(rows) - sum(errors.values())
print(f"{correct} of {len(rows)} correct ({correct / len(rows):.1%})")
print(errors.most_common(3))
```

## Run the notebooks

Start Jupyter from the repository root so the relative paths point to the included [datasets](Datasets). The notebooks use Python, pandas, NumPy, Matplotlib, Seaborn and scikit-learn. The [Python script versions](Alternative%20python%20scripts) are also available.

Data source · [UCI Letter Recognition](https://archive.ics.uci.edu/dataset/59/letter+recognition)
