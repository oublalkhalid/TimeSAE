# ECG Survey Response Analysis

This script aggregates responses from a multi-round visual explanation survey comparing explanation methods applied to ECG classification models. The study design and dataset are based on the work available at:

> NESL Explainability Study: [https://github.com/nesl/Explainability-Study](https://github.com/nesl/Explainability-Study)

The survey methodology is similar to the one described in the following paper:

> Sundararajan, V., Taly, A., & Yan, Q. (2020). *How Can I Explain This to You? An Empirical Study of Deep Neural Network Explanation Methods*. In NeurIPS 2020.  
> [Link to paper](https://proceedings.neurips.cc/paper/2020/file/2c29d89cc56cdb191c60db2f0bae796b-Paper.pdf)

---

## Purpose

This script processes participant responses to determine the preference frequency for each explanation method. It computes:

- Number of times each method was preferred (`win`)
- Number of times each method was not preferred (`lose`)
- Total comparisons per method
- Win ratio per method
- Total number of surveys and responses

---

## Explanation Methods

The explanation methods compared in the survey are:

- `example` – Example-based explanation  
- `gradcampp` – Grad-CAM++  
- `saliencymap` – Saliency Map (gradient-based)  
- `shap` – SHapley Additive exPlanations

---

## Data Structure

The responses are stored as `.csv` files in the following directories:

```
./round_1/
./round_2/
./round_3/
./round_4/
./round_5/
```

Each CSV file contains responses from a single survey participant.

---

## Script Logic

- Iterates through all `.csv` files in the `round_*` folders.
- For each comparison, increments the win count for the selected method and the loss count for the non-selected method.
- Calculates total comparisons and win ratios.
- Prints summary statistics.

The first 5 surveys are excluded from the total participant count (`num_people = num_surveys - 5`) to account for internal or test runs.

---

## Example Output
```
example: total: 150 ratio: 42.7%
gradcampp: total: 160 ratio: 51.2%
saliencymap: total: 155 ratio: 45.1%
shap: total: 165 ratio: 38.7%
Collected 45 surveys from 40 people. Received 200 responses.
```


---

## Requirements

- Python 3
- Standard libraries: `os`, `csv`

No external dependencies are required.

---

## Usage

Make sure the script is in the same directory as the `round_*` folders. Run:

```bash
python analyze_survey.py
