# Dataset

`diabetes.csv` is the 768-row Pima Indians Diabetes dataset used in the project
brief, with eight input columns and the binary `Outcome` column.

- Original listing: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- Downloaded copy: https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv
- Plotly documents that this copy comes from Kaggle: https://plotly.com/r/splom/
- Retrieved: 30 November 2026. The CSV is bundled unchanged for offline use.
- SHA-256: `698c203a14aa31941d2251175330c9199f3ccdb31597abbba2a3e35416257a72`

The source dataset is credited to the National Institute of Diabetes and
Digestive and Kidney Diseases. Its historical population is limited to adult
women of Pima Indian heritage. Results should not be generalized to other
populations without separate validation. Consult the original dataset listing
for its terms and provenance.

| Column | Meaning |
| --- | --- |
| Pregnancies | Number of pregnancies |
| Glucose | Two-hour plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skinfold thickness |
| Insulin | Two-hour serum insulin |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Dataset's diabetes pedigree score |
| Age | Age in years |
| Outcome | Dataset label: 0 or 1 |

Zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI are treated as
missing measurements. Zero pregnancies is retained. No rows are discarded.
