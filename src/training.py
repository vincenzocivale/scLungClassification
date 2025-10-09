import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import Trainer
from collections import Counter
from typing import List

class BalancedTrainer(Trainer):
    """
    A Trainer subclass that utilizes a WeightedRandomSampler to address class imbalance
    during training. This ensures that each batch has a balanced representation of classes.
    """
    def _get_train_dataloader(self) -> DataLoader:
        """
        Returns a training DataLoader equipped with a WeightedRandomSampler.
        """
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        # Assumes the dataset has a 'label' column.
        labels: List[int] = [sample['label'] for sample in self.train_dataset]
        
        # Calculate weights for each class (inverse frequency)
        class_counts = Counter(labels)
        num_samples = len(labels)
        class_weights = {label: num_samples / count for label, count in class_counts.items()}
        
        # Assign a weight to each sample in the dataset
        sample_weights = torch.tensor(
            [class_weights[label] for label in labels], dtype=torch.float
        )

        # Create the WeightedRandomSampler
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(self.train_dataset),
            replacement=True
        )

        # The rest of this method is copied from the parent Trainer class,
        # with the sampler argument added to the DataLoader.
        return DataLoader(
            self.train_dataset,
            batch_size=self._train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )