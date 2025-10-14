# %%
from datasets import load_dataset, load_from_disk
from transformers import TrainingArguments
from sklearn.metrics import f1_score
import numpy as np
import wandb
from transformers import EarlyStoppingCallback

from src.dataset import prepare_dataset_for_training
from src.model import EmbeddingClassifierConfig, EmbeddingClassifier
from src.training import BalancedTrainer

# %%
dataset = load_from_disk("/equilibrium/datasets/TCGA-histological-data/scDataset/lung_embeddings_reformatted")

# %%
dataset['train'] = dataset['train'].rename_column("cell_type", "labels") # type: ignore

# %%
# split train, validation and test
train_testvalid = dataset["train"].train_test_split(test_size=0.2, seed=42, stratify_by_column="labels") # type: ignore
test_valid = train_testvalid["test"].train_test_split(test_size=0.5, seed=42, stratify_by_column="labels")
dataset = {
    "train": train_testvalid["train"],
    "validation": test_valid["train"],
    "test": test_valid["test"],
}

# %%
config = EmbeddingClassifierConfig(
    embedding_dim=3072,
    num_labels=len(np.unique(dataset['validation']['labels'])),
    hidden_dims=[3072, 1024, 512],
    dropout=0.1
)
model = EmbeddingClassifier(config)

# %%
run_name = f"PCA_hdims_{'_'.join(map(str, config.hidden_dims))}_dropout_{config.dropout}"

# %%
wandb_project = "scLungClassification"
wandb.init(project=wandb_project, name=run_name)

# %%
early_stopping = EarlyStoppingCallback(early_stopping_patience=5)

from sklearn.decomposition import PCA

# Applica PCA ai dati di training
pca = PCA(n_components=512, random_state=42)

X_train = np.stack(dataset['train']['embedding'])
X_val = np.stack(dataset['validation']['embedding'])
X_test = np.stack(dataset['test']['embedding'])

X_train_pca = pca.fit_transform(X_train)
X_val_pca = pca.transform(X_val)
X_test_pca = pca.transform(X_test)

dataset['train'] = dataset['train'].remove_columns("embedding").add_column("embedding", list(X_train_pca))
dataset['validation'] = dataset['validation'].remove_columns("embedding").add_column("embedding", list(X_val_pca))
dataset['test'] = dataset['test'].remove_columns("embedding").add_column("embedding", list(X_test_pca))



dataset["train"].set_format(type="torch")
dataset["validation"].set_format(type="torch")
dataset["test"].set_format(type="torch")

# %%
def compute_metrics(p):
    preds = p.predictions.argmax(-1)
    labels = p.label_ids
    accuracy = (preds == labels).mean()
    f1 = f1_score(labels, preds, average='weighted')
    return {"accuracy": accuracy, 'f1': f1}

training_args = TrainingArguments(
    output_dir=f"/equilibrium/datasets/TCGA-histological-data/scDataset/lung/results/{run_name}",  

    num_train_epochs=100,                   
    per_device_train_batch_size=1024,        
    per_device_eval_batch_size=1024,         

    logging_strategy="steps",               
    logging_steps=50,                       
    eval_strategy="epoch",            
    save_strategy="epoch",                  
    load_best_model_at_end=True,            
    metric_for_best_model="f1",    

    fp16=True,                              
    warmup_steps=100,                       # Number of steps for a linear warmup from 0 to learning_rate
    weight_decay=0.01,                      # Apply weight decay for regularization

    dataloader_num_workers=2,
    dataloader_pin_memory=True,
)

# %%
trainer = BalancedTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    compute_metrics=compute_metrics,
    callbacks=[early_stopping]
)

# %%
trainer.train()


