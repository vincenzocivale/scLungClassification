import numpy as np
import datasets
import os
from tqdm import tqdm

dataset1 = datasets.load_from_disk("/equilibrium/datasets/TCGA-histological-data/scDataset/lung_embeddings_reformatted")

# # --- STEP 1: Campionamento per controllo veloce ---
# # Invece di controllare TUTTI gli embeddings, campiona solo una porzione
# sample_size = min(1000000, len(dataset1['train']))
# sample_indices = np.random.choice(len(dataset1['train']), sample_size, replace=False)

# print(f"📊 Controllo normalizzazione su {sample_size} campioni...")
# sample_embeddings = np.array([dataset1['train'][int(i)]['embedding'] for i in sample_indices])
# l2_norms = np.linalg.norm(sample_embeddings, axis=1)
# is_normalized = np.allclose(l2_norms, 1.0, atol=1e-3)

# print(f"Mean L2 norm (campione): {l2_norms.mean():.6f}")
# print(f"Std L2 norm (campione): {l2_norms.std():.6f}")
# print(f"Sono normalizzati? {is_normalized}")

is_normalized = False  # Forza la normalizzazione per dimostrazione

if is_normalized:
    print("✅ Il dataset è già normalizzato. Nessuna azione necessaria.")
else:
    print("⚙️  Normalizzazione in corso con elaborazione batch...")
    
    # --- METODO 1: Usa map() con batching (PIÙ VELOCE) ---
    def normalize_batch(batch):
        """Normalizza un batch di embeddings"""
        embeddings = np.array(batch['embedding'])
        l2_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        safe_l2_norms = np.where(l2_norms == 0, 1, l2_norms)
        normalized = embeddings / safe_l2_norms
        normalized = np.nan_to_num(normalized, nan=0.0)
        return {'embedding': normalized.tolist()}
    
    # Usa batch processing con multiprocessing
    dataset1['train'] = dataset1['train'].map(
        normalize_batch,
        batched=True,
        batch_size=1000, 
        num_proc=os.cpu_count(),  # Usa tutti i core disponibili
        desc="Normalizzazione embeddings"
    )
    
    # --- STEP 4: Salva su disco ---
    save_path = "/equilibrium/datasets/TCGA-histological-data/scDataset/lung_dataset_normalized"
    os.makedirs(save_path, exist_ok=True)
    
    print("💾 Salvataggio in corso...")
    dataset1.save_to_disk(save_path)
    print(f"✅ Dataset normalizzato e salvato in: {save_path}")
    
    # Verifica finale su un campione
    print("\n🔍 Verifica finale...")
    final_sample = np.array([dataset1['train'][i]['embedding'] for i in range(min(1000, len(dataset1['train'])))])
    final_norms = np.linalg.norm(final_sample, axis=1)
    print(f"Mean L2 norm finale: {final_norms.mean():.6f}")
    print(f"Std L2 norm finale: {final_norms.std():.6f}")