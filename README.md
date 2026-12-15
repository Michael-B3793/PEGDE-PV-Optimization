# PEGDE Concentration Photovoltaic Performance Project

This project analyzes how PEGDE doping concentration affects photovoltaic device performance and uses small-sample interpolation/modeling to identify an optimal concentration window.

## Data

The default input file is:

`pegde_photovoltaic_data.xlsx`

Expected columns:

- `PEGDE-doping content`
- `Jsc (mA/cm^2)`
- `Voc (V)`
- `FF (%)`
- `Pmax (mW)`
- `Vmax(V)`
- `Imax(mA)`
- `PCE(%)`

## Methods

- Piecewise linear interpolation as the main concentration-response optimization method.
- Fixed interpolation step of `0.05`, producing about 101 rows from 0 to 5.
- Random train/validation/test split on the interpolated table, defaulting to 70%/15%/15%.
- Input features: `jsc_linear`, `voc_linear`, `ff_linear`, `pmax_linear`, `vmax_linear`, `imax_linear`, and `pce_linear`.
- Label column: `pegde`.
- The only response-surface model is `Attention adversarial neural network`.
- The neural network uses train-only standardization, feature-token Multi-Head Attention, residual LayerNorm blocks, Dropout, and validation-driven hyperparameter selection.
- Main-model training includes GradientTape-based input adversarial training: input gradients are used to generate perturbed samples, and clean plus adversarial losses are optimized jointly.

## Run In PyCharm

Install dependencies manually:

```powershell
pip install -r requirements.txt
```

TensorFlow is required for the main attention/adversarial model. Use a TensorFlow-compatible Python environment; if TensorFlow import fails with a native DLL/runtime error, fix or recreate that environment before running the full analysis.

For native Windows NVIDIA GPU training, use the pinned TensorFlow 2.10 environment instead of the default latest TensorFlow environment:

```powershell
conda env create -f environment-win-gpu-tf210.yml
conda activate pegde_tf210_gpu
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

If you build the environment manually, install `requirements-win-gpu-tf210.txt` instead of `requirements.txt`.
TensorFlow 2.10 is the last native-Windows TensorFlow release with NVIDIA GPU support; very new GPUs may still require WSL2 with a newer TensorFlow/CUDA stack.

Run the analysis:

```powershell
python -X utf8 scripts/run_analysis.py
```

Optional custom interpolation step:

```powershell
python -X utf8 scripts/run_analysis.py --step 0.05
```

Optional custom random split:

```powershell
python -X utf8 scripts/run_analysis.py --random-state 42 --train-frac 0.70 --val-frac 0.15
```

## Outputs

Tables:

- `outputs/tables/cleaned_data.csv`
- `outputs/tables/dense_predictions.csv`
- `outputs/tables/interpolated_split_data.csv`
- `outputs/tables/standardized_mlp_training_data.csv`
- `outputs/tables/standardized_mlp_metrics.csv`
- `outputs/tables/standardized_mlp_predictions.csv`
- `outputs/tables/standardized_mlp_latent_features.csv`
- `outputs/tables/attention_adversarial_training_history.csv`
- `outputs/tables/standardized_mlp_shap_values.csv`
- `outputs/tables/selected_model_curve.csv`
- `outputs/tables/optimization_summary.csv`

Report:

- `outputs/report.md`

## Interpretation Rule

The random split is performed on interpolated data, not independent experimental repeats. Treat the result as inverse model fitting on the interpolated response surface, not as strict external generalization. The recommended next experiment is to add replicate devices around the predicted high-performance window.
