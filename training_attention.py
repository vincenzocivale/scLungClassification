# %%
from datasets import load_dataset, load_from_disk
from transformers import TrainingArguments
from sklearn.metrics import f1_score
import numpy as np
import wandb
from transformers import EarlyStoppingCallback

from src.dataset import prepare_dataset_for_training
from src.model import EmbeddingClassifierConfig, EmbeddingClassifier, AttentionClassifierConfig, AttentionClassifier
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
config = AttentionClassifierConfig(
    embedding_dim=3072,
    num_labels=len(np.unique(dataset['validation']['labels'])),
    architecture="wide",
    hidden_dim=4096,
    dropout=0.1,
    activation="gelu",
)
model = AttentionClassifier(config)

# %%
run_name = f"AttentionClassifier_hdims_{'_'.join(str(config.hidden_dim))}_dropout_{config.dropout}"

# %%
wandb_project = "scLungClassification"
wandb.init(project=wandb_project, name=run_name)

# %%
early_stopping = EarlyStoppingCallback(early_stopping_patience=5)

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
    per_device_train_batch_size=256,        
    per_device_eval_batch_size=256,         

    logging_strategy="steps",               
    logging_steps=50,                       
    eval_strategy="epoch",            
    save_strategy="epoch",                  
    load_best_model_at_end=True,            
    metric_for_best_model="f1",    

    fp16=True,


    dataloader_num_workers=2,
    dataloader_pin_memory=True,

    learning_rate=5e-4,  
    warmup_steps=500,  
    weight_decay=0.01,
    lr_scheduler_type="cosine", 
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

# log performance on test set
test_results = trainer.evaluate(eval_dataset=dataset["test"])
wandb.log(test_results)

