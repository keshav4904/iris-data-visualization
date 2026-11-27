# Iris Data Visualization

InternCircle Project 02 — Data Visualization with Matplotlib & Seaborn.

This project explores the classic Iris dataset: 150 flowers, three equally represented species, and four numerical measurements in centimeters. The goal is to use the right chart for each question, communicate measured findings, and provide a reproducible dashboard.

## Dataset

Source: scikit-learn's bundled Iris dataset (Fisher, 1936; originally collected by Edgar Anderson). The exported [CSV](data/iris.csv) has 150 observations, no missing cells, and 50 flowers each of setosa, versicolor and virginica. The numeric columns are sepal length, sepal width, petal length and petal width; species is categorical.

## Dashboard

![Four-panel Iris dashboard](visualizations/dashboard.png)

## Questions and results

| Question | Chart | Measured takeaway |
|---|---|---|
| How are petal lengths distributed? | [Histogram](visualizations/histogram.png) | 50 of 150 flowers have petals shorter than 2 cm. |
| How do typical petal lengths differ by species? | [Box plot](visualizations/boxplot.png) | Median petal lengths are 1.50, 4.35 and 5.55 cm for setosa, versicolor and virginica. |
| Which species has the largest mean petals? | [Bar chart](visualizations/bar_chart.png) | Mean petal lengths are 1.46, 4.26 and 5.55 cm, respectively; virginica has the largest mean. |
| Are longer petals also wider? | [Scatter plot](visualizations/scatter_plot.png) | Petal length and width have a strong positive Pearson correlation (r = 0.963). |
| Which measurements move together most strongly? | [Heatmap](visualizations/correlation_heatmap.png) | Petal length and width show the highest absolute off-diagonal correlation (r = 0.963). |

The scatter plot reveals that setosa is clearly separated from the other two species by petal dimensions, while versicolor and virginica partly overlap. Correlation is association, not causation; these observations describe this sample and do not establish biological mechanisms.

## Reproduce the project

Use Python 3.10 or later in a terminal at the repository root:

    python -m pip install -r requirements.txt
    python src/visualize.py
    jupyter notebook notebooks/iris_analysis.ipynb

The script recreates the CSV, five charts and 2 x 2 dashboard at 150 DPI. The notebook includes the analysis, chart code calls, numeric checks and saved outputs. Colours encode species consistently; scatter markers also distinguish species. The bar chart starts at zero and the correlation scale spans -1 to +1.

## Repository contents

- data/iris.csv — dataset
- notebooks/iris_analysis.ipynb — analysis notebook
- src/visualize.py — reproducible charting script
- visualizations/ — five charts and dashboard
- requirements.txt — Python dependencies

## Dataset citation

Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. Annals of Eugenics, 7(2), 179–188. Dataset distributed with scikit-learn.
