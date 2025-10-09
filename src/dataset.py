from datasets import Dataset
from typing import Dict, Tuple

def prepare_dataset_for_training(
    dataset: Dataset,
    column_mapping: Dict[str, str],
    label_column: str
) -> Tuple[Dataset, Dict[str, int]]:
    """
    Prepares a Hugging Face Dataset for classification training.

    This function renames specified columns to match the expected 'text'
    and 'label' format and encodes string labels into integer IDs.

    Args:
        dataset (Dataset): The dataset to preprocess.
        column_mapping (Dict[str, str]): A dictionary to map existing column
                                         names to new names.
                                         Example: {'old_input': 'text', 'old_output': 'label'}
        label_column (str): The name of the target column containing string labels.
                            This should be the *original* name of the label column.

    Returns:
        Tuple[Dataset, Dict[str, int]]: A tuple containing the processed dataset
                                        and a dictionary mapping string labels to integer IDs.
    """
    # 1. Rename columns to the desired format
    processed_dataset = dataset.rename_columns(column_mapping)

    # 2. Create a mapping from unique string labels to integers
    unique_labels = sorted(list(processed_dataset.unique(column_mapping[label_column])))
    label2id = {label: i for i, label in enumerate(unique_labels)}

    # 3. Encode the string labels into integer IDs
    def encode_labels(batch):
        batch[column_mapping[label_column]] = [
            label2id[label] for label in batch[column_mapping[label_column]]
        ]
        return batch

    processed_dataset = processed_dataset.map(encode_labels, batched=True)

    return processed_dataset, label2id

