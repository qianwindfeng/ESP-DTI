# ESP-DTI

## Overview
This project implements an enhanced model for predicting drug-target interactions using a progressive sample selection approach. The model evaluates performance on validation and test sets every epoch and saves the best model based on validation metrics.

## Features
- Progressive sample selection for improved training efficiency.
- Evaluation on validation and test sets during training.
- Saving of the best model based on validation metrics (AUC, AUPR, F1 score).
- Support for cross-attention mechanisms in the neural network.

## Requirements
- Python 3.8 or higher
- PyTorch
- NumPy
- tqdm
- esm-fair



## Usage
To run the model, use the following command:

```bash
python predict1.py --data_dir <path-to-data-directory> --epochs <number-of-epochs> --batch_size <batch-size> --learning_rate <learning-rate> --use_clip
```

### Command Line Arguments
- `--data_dir`: Directory containing the drug-target dataset (train/random/test).
- `--epochs`: Number of training epochs (default: 200).
- `--batch_size`: Batch size for training (default: 128).
- `--learning_rate`: Learning rate for the optimizer (default: 0.001).
- `--use_cross_attention`: Enable cross attention mechanism for feature fusion (optional).
- `--hidden_dims`: Hidden dimensions for the neural network, comma-separated (default: '512,256,128').
- `--dropout`: Dropout rate for regularization (default: 0.3).
- `--initial_threshold`: Initial confidence threshold for sample selection (default: 0.9).
- `--min_threshold`: Minimum confidence threshold for sample selection (default: 0.5).
- `--contrastive_ratio`: Remaining sample ratio to start contrastive learning (default: 0.5).
- `--recall_ratio`: Target ratio for sample recall (default: 0.5).
- `--output_dir`: Directory to save results and visualizations (default: 'drug_target_results').

## Example
```bash
python predict1.py --data_dir bindingdb/random --use_cross_attention --epochs 100 --batch_size 64 --learning_rate 0.001
```
## Dataset Splitting
If you want to re-split the dataset, we also provide corresponding scripts. First, run `split1.py`, which will divide the dataset into different starting scenarios based on your needs. Then, run `split2.py` to further split the data into training, validation, and test sets.

### Usage
To run the splitting scripts, use the following commands:

```bash
python split1.py --data_dir <path-to-data-directory> --output_dir <output-directory>
python split2.py --data_dir <path-to-output-directory-from-split1> --output_dir <final-output-directory>
```

- `--data_dir`: Directory containing the original dataset.
- `--output_dir`: Directory to save the split datasets.

## Results
The model will save the best validation and test models in the specified output directory, along with a summary of the results.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.



