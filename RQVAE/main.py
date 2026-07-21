import argparse
import random
import torch
import numpy as np
import logging
import os
import pickle
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA

from datasets import EmbDataset
from models.rqvae import RQVAE
from trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="RQVAE Training")

    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--epochs", type=int, default=5000, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=2048, help="batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="number of workers")
    parser.add_argument("--eval_step", type=int, default=50, help="eval step")
    parser.add_argument("--learner", type=str, default="AdamW", help="optimizer")
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="constant",
        help="scheduler",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=50,
        help="warmup epochs",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="l2 regularization weight",
    )

    parser.add_argument(
        "--in_dim",
        type=int,
        default=128,
        help="input dimension",
    )
    parser.add_argument(
        "--e_dim",
        type=int,
        default=64,
        help="vq codebook embedding size",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[512, 256, 128],
        help="hidden sizes of every layer",
    )
    parser.add_argument(
        "--num_emb_list",
        type=int,
        nargs="+",
        default=[256, 256, 256],
        help="embedding count of every vq layer",
    )
    parser.add_argument(
        "--dropout_prob",
        type=float,
        default=0.0,
        help="dropout ratio",
    )
    parser.add_argument(
        "--bn",
        type=bool,
        default=False,
        help="use batch normalization",
    )

    parser.add_argument(
        "--pca_dim",
        type=int,
        default=0,
        help="PCA dimension; 0 disables PCA",
    )
    parser.add_argument(
        "--pca_whiten",
        type=bool,
        default=True,
        help="whether to whiten PCA",
    )

    parser.add_argument(
        "--loss_type",
        type=str,
        default="mse",
        help="loss type",
    )
    parser.add_argument(
        "--quant_loss_weight",
        type=float,
        default=1.0,
        help="vq quantization loss weight",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.25,
        help="commitment loss weight",
    )

    parser.add_argument(
        "--vq_type",
        type=str,
        default="vq",
        choices=["vq", "ema"],
        help="vq type",
    )
    parser.add_argument(
        "--kmeans_init",
        type=bool,
        default=True,
        help="use k-means initialization",
    )
    parser.add_argument(
        "--kmeans_iters",
        type=int,
        default=100,
        help="maximum k-means iterations",
    )
    parser.add_argument(
        "--sk_epsilons",
        type=float,
        nargs="+",
        default=[0.0, 0.0, 0.0],
        help="sinkhorn epsilons",
    )
    parser.add_argument(
        "--sk_iters",
        type=int,
        default=50,
        help="maximum sinkhorn iterations",
    )
    parser.add_argument(
        "--decay",
        type=float,
        default=0.99,
        help="EMA decay rate",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-5,
        help="EMA epsilon",
    )

    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="input data path",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="GPU or CPU device",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2024,
        help="random seed",
    )

    parser.add_argument("--save_limit", type=int, default=5)
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="./checkpoints",
        help="model output directory",
    )
    parser.add_argument(
        "--ckpt_name",
        type=str,
        default="rqvae",
        help="checkpoint name",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(f"{args.ckpt_name}.log"),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("RQVAE Training Configuration:")
    for key, value in vars(args).items():
        logger.info(f"  {key}: {value}")
    logger.info("=" * 60)

    logger.info(f"Loading dataset from {args.data_path}")
    data = EmbDataset(args.data_path)

    if hasattr(data, "embeddings"):
        actual_dim = (
            data.embeddings.shape[1]
            if hasattr(data.embeddings, "shape")
            else data.dim
        )
    else:
        actual_dim = data.dim

    logger.info(f"Actual data dimension: {actual_dim}")
    logger.info(f"Model input dimension (--in_dim): {args.in_dim}")

    if actual_dim != args.in_dim:
        logger.warning(
            f"Data dimension ({actual_dim}) does not match "
            f"model input dimension ({args.in_dim})"
        )
        logger.warning("Using the configured model input dimension for training")

    pca = None
    original_dim = actual_dim

    if args.pca_dim > 0:
        logger.info(
            f"Applying PCA to reduce dimension from "
            f"{original_dim} to {args.pca_dim}"
        )

        all_data = []
        for i in range(len(data)):
            all_data.append(data[i].numpy())
        all_data = np.array(all_data)

        pca = PCA(
            n_components=args.pca_dim,
            whiten=args.pca_whiten,
        )
        all_data = pca.fit_transform(all_data)

        data.embeddings = all_data
        data.dim = args.pca_dim
        args.in_dim = args.pca_dim

        pca_path = os.path.join(args.ckpt_dir, "pca.pkl")
        os.makedirs(args.ckpt_dir, exist_ok=True)

        with open(pca_path, "wb") as file:
            pickle.dump(pca, file)

        logger.info(f"PCA object saved to {pca_path}")
        logger.info(
            f"Explained variance ratio: "
            f"{pca.explained_variance_ratio_.sum():.4f}"
        )
    else:
        if args.in_dim != 1152:
            logger.warning(
                f"Setting input dimension from {args.in_dim} to 1152"
            )
            args.in_dim = 1152

    model = RQVAE(
        in_dim=args.in_dim,
        num_emb_list=args.num_emb_list,
        e_dim=args.e_dim,
        layers=args.layers,
        dropout_prob=args.dropout_prob,
        bn=args.bn,
        loss_type=args.loss_type,
        quant_loss_weight=args.quant_loss_weight,
        beta=args.beta,
        kmeans_init=args.kmeans_init,
        kmeans_iters=args.kmeans_iters,
        vq_type=args.vq_type,
        sk_epsilons=args.sk_epsilons,
        sk_iters=args.sk_iters,
        decay=args.decay,
        eps=args.eps,
    )

    device = torch.device(args.device)
    model = model.to(device)

    logger.info(f"Model architecture:\n{model}")
    logger.info(f"Model input dimension: {args.in_dim}")

    if args.kmeans_init:
        logger.info("Initializing codebooks with k-means...")

        data_loader_init = DataLoader(
            data,
            batch_size=min(args.batch_size * 4, len(data)),
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        all_data = []
        for batch in data_loader_init:
            all_data.append(batch.to(device))
        all_data = torch.cat(all_data, dim=0)

        model.generate_codebook(all_data, device)
        logger.info("Codebook initialization completed.")

    data_loader = DataLoader(
        data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    trainer = Trainer(args, model, len(data_loader), logger)
    best_loss, best_collision_rate = trainer.fit(data_loader)

    logger.info("Training completed!")
    logger.info(f"Best Loss: {best_loss:.6f}")
    logger.info(f"Best Collision Rate: {best_collision_rate:.6f}")