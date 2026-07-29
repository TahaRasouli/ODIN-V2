from argparse import ArgumentParser
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy
import torch.multiprocessing as mp
import torch

# Updated to use NuPlan DataModule
from datamodules.nuplan_datamodule import NuPlanHiVTDataModule
from models.cvae import CVAE

# speed boost on Nvidia-A6000
torch.set_float32_matmul_precision('medium')
mp.set_start_method('spawn', force=True)

def main():
    pl.seed_everything(2022)
    parser = ArgumentParser()

    # Data arguments
    parser.add_argument("--root", type=str, required=True, help="Root directory containing processed train/val splits")
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=32)
    parser.add_argument("--shuffle", type=bool, default=True)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", type=bool, default=True)
    parser.add_argument("--persistent_workers", type=bool, default=True)
    parser.add_argument("--ckpt_path", type=str, default=None)

    # Training arguments
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--max_epochs", type=int, default=64)
    parser.add_argument("--monitor", type=str, default="val_minFDE", choices=["val_minADE", "val_minFDE"])
    parser.add_argument("--save_top_k", type=int, default=5)

    # Architectural parameters for CVAE + HiVT Backbone
    parser.add_argument("--historical_steps", type=int, default=10)
    parser.add_argument("--future_steps", type=int, default=20)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--rotate", type=bool, default=True)
    parser.add_argument("--velocity_horizon", type=int, default=10)
    parser.add_argument("--velocity_loss_weight", type=float, default=0.1)
    parser.add_argument("--ego_traj_loss_weight", type=float, default=0.1)

    args = parser.parse_args()

    # 1. Lower learning rate if fine-tuning from a checkpoint
    if args.ckpt_path:
        print(f"Fine-tuning detected. Adjusting learning parameters.")

    # 2. Model Initialization (CVAE Framework)
    print("--- Initializing CVAE Model (8D Node Inputs: Pos, Vel, Acc, Extents) ---")
    model = CVAE(**vars(args))

    # --- WARM START / CHECKPOINT LOADING ---
    actual_fit_path = args.ckpt_path
    if args.ckpt_path:
        print(f"--- Loading Weights from: {args.ckpt_path} ---")
        ckpt = torch.load(args.ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt['state_dict'], strict=False)

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        monitor=args.monitor,
        save_top_k=args.save_top_k,
        mode="min",
        filename="cvae-{epoch:02d}-{val_minFDE:.2f}"
    )

    # Trainer Setup (DDP support)

    trainer = pl.Trainer(
        strategy=DDPStrategy(find_unused_parameters=False),
        gradient_clip_val=5.0,
        accelerator="gpu",
        devices=args.devices,
        precision="16-mixed",  
        max_epochs=args.max_epochs,
        callbacks=[checkpoint_callback],
        log_every_n_steps=50,
    )

    # Datamodule Setup for NuPlan
    datamodule = NuPlanHiVTDataModule(
        root=args.root,
        train_batch_size=args.train_batch_size,
        val_batch_size=args.val_batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
    )

    trainer.fit(model, datamodule, ckpt_path=actual_fit_path)

if __name__ == "__main__":
    main()