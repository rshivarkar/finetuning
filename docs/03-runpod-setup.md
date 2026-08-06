# 03 — RunPod Setup

Rent a GPU by the hour, train, download the adapter, kill the pod.

## 1. Account & credit

1. Sign up at [runpod.io](https://www.runpod.io) and add ~$10 credit (plenty).
2. Optional but recommended: add your SSH public key under **Settings → SSH Keys**.

## 2. Deploy a pod

1. **Pods → Deploy**.
2. Pick a GPU — any of these easily fits QLoRA on a 3B model:

   | GPU | VRAM | ~$/hr (secure) | Note |
   |---|---|---|---|
   | RTX 4090 | 24 GB | ~$0.6 | fast, cheap — good default |
   | RTX A5000 | 24 GB | ~$0.4 | cheapest fine |
   | A40 | 48 GB | ~$0.8 | headroom for bigger models later |

3. **Template**: choose the official **PyTorch** template (e.g.
   `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`). CUDA ≥ 12.1 is fine.
4. **Disk**: 50 GB container disk is enough (model + checkpoints ~15 GB).
5. Deploy on **Secure Cloud**, On-Demand (Spot is cheaper but can be reclaimed mid-training).

## 3. Connect

Either click **Connect → Start Web Terminal** in the RunPod console, or SSH
(command shown under **Connect → SSH**):

```bash
ssh root@<pod-ip> -p <port> -i ~/.ssh/id_ed25519
```

Also exposed by the template: **JupyterLab** on port 8888 if you prefer notebooks.

## 4. Run the example

```bash
git clone <this-repo-url>
cd finetuning/example-01-qlora
pip install -r requirements.txt
python prepare_data.py
python train.py            # watch the loss go down
python inference.py        # base vs fine-tuned, side by side
```

First run downloads the 4-bit model (~2 GB) from Hugging Face — no token or
approval needed for Qwen.

## 5. Get your results off the pod

The trained adapter is small (~100 MB). Options:

```bash
# from your local machine (uses the pod's SSH details)
scp -P <port> -r root@<pod-ip>:/workspace/finetuning/example-01-qlora/outputs/adapter ./adapter
```

or push it to the Hugging Face Hub from the pod:

```bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli upload <your-username>/qwen25-3b-persona outputs/adapter
```

## 6. STOP THE POD

Billing runs while the pod exists — **Terminate** it when done (Stop still
bills for storage). The whole exercise should cost well under $1.

## Cost sanity check

~25 min training + ~20 min setup/experimenting on a 4090 ≈ **$0.50**.
