# Models Directory

- `configs/` — model configuration files (small, tracked in Git).
- `checkpoints/` — saved model weights, optimizer states, and resume artifacts. **Never committed to Git.**

## Rule

Checkpoints live on the lab PC (the training machine). Copy a checkpoint to the home PC manually (external drive / cloud) only when you need to evaluate it there, and place it at the same relative path.

The model architecture, tokenizer, and hyperparameter decision slots are in `../docs/06-models-and-hyperparameters.md`. Nothing is finalized until those slots are filled, the config is hashed, and the hash is recorded in the run registry.
