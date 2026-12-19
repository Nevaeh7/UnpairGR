import logging
import math
import os
from collections import defaultdict
from time import time

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

if __package__:
    from .device_utils import is_cuda_device
    from .utils import ensure_dir, set_color
else:
    from device_utils import is_cuda_device
    from utils import ensure_dir, set_color


class UMAGRTrainer:
    def __init__(self, args, model):
        self.args = args
        self.model = model
        self.logger = logging.getLogger()

        self.lr = args.lr
        self.learner = args.learner
        self.weight_decay = args.weight_decay
        self.epochs = args.epochs
        self.eval_step = min(args.eval_step, self.epochs)
        self.device = torch.device(args.device)
        self.pin_memory = is_cuda_device(self.device)
        self.ckpt_dir = args.ckpt_dir
        ensure_dir(self.ckpt_dir)

        self.best_loss = np.inf
        self.best_val_loss = np.inf
        self.best_collision_rate = np.inf
        self.best_ckpt = "best_umagr_model.pth"

        self.model = self.model.to(self.device)
        self.optimizer = self._build_optimizer()
        self.scheduler = None

    def _build_optimizer(self):
        params = self.model.parameters()
        learner = self.learner.lower()
        if learner == "adam":
            return optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)
        if learner == "adamw":
            return optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        if learner == "sgd":
            return optim.SGD(params, lr=self.lr, weight_decay=self.weight_decay)
        self.logger.warning("Unknown optimizer %s, fallback to AdamW", self.learner)
        return optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)

    def _build_scheduler(self, steps_per_epoch: int, rounded=False):
        total_steps = max(1, steps_per_epoch * self.epochs)
        warmup = total_steps * self.args.warmup_ratio
        warmup_steps = max(1, round(warmup) if rounded else int(warmup))
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

    def _to_device(self, batch):
        if batch is None:
            return None
        if isinstance(batch, dict):
            return {k: v.to(self.device) for k, v in batch.items()}
        return batch.to(self.device)

    def _save_checkpoint(self, epoch: int, val_loss: float, collision_rate: float):
        ckpt_path = os.path.join(self.ckpt_dir, self.best_ckpt)
        torch.save(
            {
                "args": self.args,
                "epoch": epoch,
                "best_loss": self.best_loss,
                "best_val_loss": self.best_val_loss,
                "best_collision_rate": self.best_collision_rate,
                "state_dict": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            ckpt_path,
            pickle_protocol=4,
        )
        self.logger.info("%s: %s", set_color("Saving current", "blue"), ckpt_path)

    @torch.no_grad()
    def initialize_observed(self, streams, seed):
        """Fit all four residual codebooks from visible training features only."""
        model = self.model
        model.eval()
        groups = {}
        for route, dataset in streams.items():
            if dataset is None or not len(dataset):
                continue
            encoded = []
            for offset in range(0, min(4096, len(dataset)), 512):
                batch = self._to_device(dataset[offset : offset + 512])
                if route == "pair":
                    text = model.pre_quant(model.encode(batch["text"], "text"))
                    image = model.pre_quant(model.encode(batch["image"], "image"))
                    encoded.append(torch.stack([(text + image) / 2, text, image]))
                else:
                    encoded.append(model.pre_quant(model.encode(batch, route)).unsqueeze(0))
            groups[route] = torch.cat(encoded, dim=1).unbind(0)
        if not groups:
            raise ValueError("At least one observed training stream is required")
        # Pool paired means, visible text and visible images in that order.
        points = []
        if "pair" in groups:
            paired, text, image = groups["pair"]
            points.extend([paired, text])
        points.extend(groups.get("text", ()))
        if "pair" in groups:
            points.append(image)
        points.extend(groups.get("image", ()))
        residual = torch.cat(points)
        if getattr(self.args, "protocol", None) == "additional":
            # The matched comparison caps the initialization sample at 3 x 4,096.
            residual = residual[:12288]
        rng = torch.Generator(device=self.device).manual_seed(seed)
        for layer in model.shared_codebook.vq_layers:
            rows = torch.randint(len(residual), (layer.n_e,), generator=rng, device=self.device)
            centers = residual[rows].clone()
            for _ in range(15):
                labels = torch.cdist(residual, centers).argmin(1)
                sums = torch.zeros_like(centers).index_add_(0, labels, residual)
                counts = torch.bincount(labels, minlength=layer.n_e).unsqueeze(1)
                centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
            layer.embedding.weight.copy_(centers)
            layer.initted = True
            residual -= centers[torch.cdist(residual, centers).argmin(1)]

    def _loss(self, pair=None, text=None, image=None, *, use_sk=False):
        return self.model.compute_phase1_loss(
            paired_text=pair["text"] if pair is not None else None,
            paired_image=pair["image"] if pair is not None else None,
            unpaired_text=text,
            unpaired_image=image,
            alpha=self.args.alpha,
            beta=self.args.beta,
            lambda_align=self.args.lambda_align,
            use_sk=use_sk,
        )

    @staticmethod
    def _active(streams):
        active = {name: ds for name, ds in streams.items() if ds is not None and len(ds)}
        if not active:
            raise ValueError("At least one nonempty observation stream is required")
        return active

    def _sample(self, streams, rng, size, steps):
        # Draw each pool independently. Single-view samples never form a pair.
        for _ in range(steps):
            batch = {}
            for name, ds in streams.items():
                rows = rng.choice(len(ds), size, replace=len(ds) < size)
                batch[name] = self._to_device(ds[rows])
            yield batch

    @torch.no_grad()
    def validate_tokenizer(self, paired_dataset=None, batch_size=2048, *, streams=None):
        self.model.eval()
        if streams is None:
            streams = self._active({"pair": paired_dataset})
        counts = defaultdict(int)
        losses = []
        for name, dataset in streams.items():
            for batch in DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=self.args.num_workers,
                pin_memory=self.pin_memory,
            ):
                batch = self._to_device(batch)
                loss, _ = self._loss(**{name: batch})
                losses.append(float(loss))
                views = batch if name == "pair" else {name: batch}
                codes, _ = self.model.get_indices(
                    text_x=views.get("text"),
                    image_x=views.get("image"),
                    use_sk=False,
                    fuse_mode=self.args.fuse_mode,
                )
                for code in codes.tolist():
                    counts[tuple(code)] += 1
        collision_rate = 1 - len(counts) / sum(counts.values())
        return float(np.mean(losses)), max(counts.values()), min(counts.values()), collision_rate

    @torch.no_grad()
    def _observed_validation(self, valid, size, steps):
        self.model.eval()
        scores = []
        for batch in self._sample(valid, np.random.default_rng(710), size, steps):
            _, stats = self._loss(**batch)
            scores.append(stats["loss_quant"] + self.args.beta * stats["loss_unpaired"])
        return float(np.mean(scores))

    def _loader_batches(self, streams):
        size = max(1, self.args.batch_size // len(streams))
        loaders = {
            name: DataLoader(
                ds,
                batch_size=min(size, len(ds)),
                shuffle=True,
                num_workers=self.args.num_workers,
                pin_memory=self.pin_memory,
                drop_last=True,
            )
            for name, ds in streams.items()
        }

        def batches(loader):
            while True:
                yield from loader

        steps = max(map(len, loaders.values()))
        iters = {name: batches(loader) for name, loader in loaders.items()}
        return steps, (
            {name: self._to_device(next(it)) for name, it in iters.items()} for _ in range(steps)
        )

    def fit(
        self,
        paired_dataset=None,
        unpaired_image_dataset=None,
        unpaired_text_dataset=None,
        *,
        validation=None,
    ):
        train = self._active(
            {"pair": paired_dataset, "text": unpaired_text_dataset, "image": unpaired_image_dataset}
        )
        observed = validation is not None
        zero_pairs = "pair" not in train
        if observed:
            valid = self._active(validation)
            self.initialize_observed(train, self.args.seed)
            # The fully unpaired comparison uses 256 examples per active stream.
            size = max(1, self.args.batch_size // (3 if zero_pairs else len(train)))
            n = sum(map(len, train.values()))
            steps_per_epoch = math.ceil(
                (self.args.catalog_size if zero_pairs else n) / self.args.batch_size
            )
            rng = np.random.default_rng(self.args.seed)
            stale = 0
        else:
            steps_per_epoch, batches = self._loader_batches(train)
        self._build_scheduler(steps_per_epoch, rounded=observed and not zero_pairs)

        for epoch_idx in range(self.epochs):
            if observed:
                if not zero_pairs:
                    rng = np.random.default_rng(self.args.seed + epoch_idx + 1)
                batches = self._sample(train, rng, size, steps_per_epoch)
            elif epoch_idx:
                _, batches = self._loader_batches(train)
            self.model.train()
            epoch_loss = 0.0
            epoch_quant = 0.0
            epoch_unpaired = 0.0
            epoch_align = 0.0
            epoch_consistency = 0.0
            epoch_usage = 0.0

            iter_data = tqdm(
                batches,
                total=steps_per_epoch,
                ncols=100,
                desc=set_color(f"Train {epoch_idx}", "pink"),
            )

            start_time = time()
            for batch in iter_data:
                self.optimizer.zero_grad()
                loss, stats = self._loss(**batch, use_sk=False)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite tokenizer loss")
                loss.backward()
                if self.args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.args.max_grad_norm, error_if_nonfinite=True
                    )
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

                epoch_loss += stats["loss_total"]
                epoch_quant += stats["loss_quant"]
                epoch_unpaired += stats["loss_unpaired"]
                epoch_align += stats["loss_align"]
                epoch_consistency += stats.get("loss_consistency", 0.0)
                epoch_usage += stats.get("loss_usage", 0.0)

            end_time = time()
            self.logger.info(
                "%s [time: %.2fs, train loss: %.4f, quant: %.4f, unpaired: %.4f, align: %.4f, consistency: %.4f, usage: %.4f]",
                set_color(f"epoch {epoch_idx} training", "green"),
                end_time - start_time,
                epoch_loss / steps_per_epoch,
                epoch_quant / steps_per_epoch,
                epoch_unpaired / steps_per_epoch,
                epoch_align / steps_per_epoch,
                epoch_consistency / steps_per_epoch,
                epoch_usage / steps_per_epoch,
            )

            self.best_loss = min(self.best_loss, epoch_loss)

            if (epoch_idx + 1) % self.eval_step and epoch_idx + 1 != self.epochs:
                continue
            if observed:
                val_steps = (
                    8
                    if zero_pairs
                    else math.ceil(sum(map(len, valid.values())) / self.args.batch_size)
                )
                val_size = max(1, self.args.batch_size // (3 if zero_pairs else len(valid)))
                score = self._observed_validation(valid, val_size, val_steps)
                self.logger.info("Epoch %d, validation loss %.6f", epoch_idx + 1, score)
                if not math.isfinite(score):
                    raise FloatingPointError("Non-finite tokenizer validation loss")
                if score < self.best_val_loss:
                    self.best_val_loss = score
                    stale = 0
                    torch.save(
                        {
                            "model": self.model.state_dict(),
                            "epoch": epoch_idx + 1,
                            "validation_loss": score,
                        },
                        os.path.join(self.ckpt_dir, "tokenizer_best.pt"),
                    )
                else:
                    stale += 1
                    if stale >= 6:
                        break
            else:
                # Preserve the fully observed workflow's original selection rule.
                evaluation = {"pair": train["pair"]} if "pair" in train else train
                val_loss, max_value, min_value, collision_rate = self.validate_tokenizer(
                    streams=evaluation
                )
                self.logger.info(
                    "%s [val_loss: %.6f, collision_rate: %.6f, max_repeat: %d, min_repeat: %d]",
                    set_color(f"epoch {epoch_idx} evaluating", "green"),
                    val_loss,
                    collision_rate,
                    max_value,
                    min_value,
                )
                if collision_rate < self.best_collision_rate or (
                    math.isclose(
                        collision_rate, self.best_collision_rate, rel_tol=0.0, abs_tol=1e-12
                    )
                    and val_loss < self.best_val_loss
                ):
                    self.best_collision_rate = collision_rate
                    self.best_val_loss = val_loss
                    self._save_checkpoint(epoch_idx, val_loss, collision_rate)

        if observed:
            best = torch.load(
                os.path.join(self.ckpt_dir, "tokenizer_best.pt"),
                map_location=self.device,
                weights_only=True,
            )
            self.model.load_state_dict(best["model"])
            self.model.eval().requires_grad_(False)
            return best["epoch"], best["validation_loss"]
        return self.best_loss, self.best_collision_rate
