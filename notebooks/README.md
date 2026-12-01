# notebooks/

For Colab/Kaggle GPU training and for analysis/figures. Rules:

- Notebooks call `gradeai` package code; no model or metric logic lives only in a notebook.
- First cell: clone the repo, `pip install -r requirements.txt && pip install -e .`, mount Drive for `data/`.
- Name them in order: `01_data_analysis.ipynb`, `02_baseline_training.ipynb`, `03_ablations.ipynb`, ...
- Clear large outputs before committing.
