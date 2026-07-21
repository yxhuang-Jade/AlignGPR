import logging
import numpy as np
import torch
from time import time
from torch import optim
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup, get_constant_schedule_with_warmup

import os
import heapq


class Trainer(object):
    def __init__(self, args, model, data_num, logger=None):
        self.args = args
        self.model = model
        self.logger = logger if logger is not None else logging.getLogger()
        
        # Training parameters
        self.lr = args.lr
        self.learner = args.learner
        self.lr_scheduler_type = args.lr_scheduler_type
        self.weight_decay = args.weight_decay
        self.epochs = args.epochs
        self.warmup_steps = args.warmup_epochs * data_num
        self.max_steps = args.epochs * data_num
        
        # Checkpoint management
        self.save_limit = args.save_limit
        self.best_save_heap = []
        self.newest_save_queue = []
        self.eval_step = min(args.eval_step, self.epochs)
        
        # Device setup
        self.device = torch.device(args.device)
        
        # Metrics tracking
        self.best_loss = np.inf
        self.best_collision_rate = np.inf
        
        # Checkpoint directory
        self.ckpt_dir = args.ckpt_dir
        self.ckpt_name = args.ckpt_name
        os.makedirs(self.ckpt_dir, exist_ok=True)
        
        # Build optimizer and scheduler
        self.optimizer = self._build_optimizer()
        self.scheduler = self._get_scheduler()
        
        # Move model to device
        self.model = self.model.to(self.device)
    
    def _build_optimizer(self):
        params = self.model.parameters()
        learner = self.learner
        learning_rate = self.lr
        weight_decay = self.weight_decay
        
        if learner.lower() == "adam":
            optimizer = optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
        elif learner.lower() == "sgd":
            optimizer = optim.SGD(params, lr=learning_rate, weight_decay=weight_decay)
        elif learner.lower() == "adagrad":
            optimizer = optim.Adagrad(params, lr=learning_rate, weight_decay=weight_decay)
        elif learner.lower() == "rmsprop":
            optimizer = optim.RMSprop(params, lr=learning_rate, weight_decay=weight_decay)
        elif learner.lower() == 'adamw':
            optimizer = optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
        else:
            self.logger.warning("Received unrecognized optimizer, set default Adam optimizer")
            optimizer = optim.Adam(params, lr=learning_rate)
        
        return optimizer
    
    def _get_scheduler(self):
        if self.lr_scheduler_type.lower() == "linear":
            lr_scheduler = get_linear_schedule_with_warmup(
                optimizer=self.optimizer,
                num_warmup_steps=self.warmup_steps,
                num_training_steps=self.max_steps
            )
        else:
            lr_scheduler = get_constant_schedule_with_warmup(
                optimizer=self.optimizer,
                num_warmup_steps=self.warmup_steps
            )
        
        return lr_scheduler
    
    def _check_nan(self, loss):
        if torch.isnan(loss):
            raise ValueError("Training loss is nan")
    
    def _train_epoch(self, train_data, epoch_idx):
        self.model.train()
        
        total_loss = 0.0
        total_recon_loss = 0.0
        total_quant_loss = 0.0
        
        iter_data = tqdm(
            train_data,
            total=len(train_data),
            ncols=100,
            desc=f"Train Epoch {epoch_idx + 1}/{self.epochs}",
            disable=self.logger.level > logging.INFO
        )
        
        for batch_idx, data in enumerate(iter_data):
            data = data.to(self.device)
            self.optimizer.zero_grad()
            
            out, rq_loss, indices = self.model(data, use_sk=False)
            loss, loss_recon = self.model.compute_loss(out, rq_loss, xs=data)
            
            self._check_nan(loss)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            total_recon_loss += loss_recon.item()
            total_quant_loss += rq_loss.item()
            
            # Update progress bar
            if batch_idx % 10 == 0:
                iter_data.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'recon': f'{loss_recon.item():.4f}',
                    'quant': f'{rq_loss.item():.4f}'
                })
        
        avg_loss = total_loss / len(train_data)
        avg_recon = total_recon_loss / len(train_data)
        avg_quant = total_quant_loss / len(train_data)
        
        return avg_loss, avg_recon, avg_quant
    
    @torch.no_grad()
    def _valid_epoch(self, valid_data):
        self.model.eval()
        
        indices_set = set()
        num_sample = 0
        
        iter_data = tqdm(
            valid_data,
            total=len(valid_data),
            ncols=100,
            desc="Evaluate",
            disable=self.logger.level > logging.INFO
        )
        
        for batch_idx, data in enumerate(iter_data):
            num_sample += len(data)
            data = data.to(self.device)
            
            indices = self.model.get_indices(data, use_sk=False)
            indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
            
            for index in indices:
                code = "-".join([str(int(_)) for _ in index])
                indices_set.add(code)
        
        collision_rate = (num_sample - len(indices_set)) / num_sample
        return collision_rate
    
    def _save_checkpoint(self, epoch, collision_rate=1.0, ckpt_file=None):
        if ckpt_file:
            ckpt_path = os.path.join(self.ckpt_dir, ckpt_file)
        else:
            ckpt_path = os.path.join(
                self.ckpt_dir, 
                f'{self.ckpt_name}_epoch_{epoch}_collision_{collision_rate:.4f}.pth'
            )
        
        state = {
            "args": self.args,
            "epoch": epoch,
            "best_loss": self.best_loss,
            "best_collision_rate": self.best_collision_rate,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
        }
        
        torch.save(state, ckpt_path, pickle_protocol=4)
        self.logger.info(f"Saved checkpoint: {ckpt_path}")
        
        return ckpt_path
    
    def _log_training_info(self, epoch_idx, train_time, avg_loss, avg_recon, avg_quant):
        log_msg = (
            f"Epoch {epoch_idx + 1}/{self.epochs} - "
            f"Time: {train_time:.2f}s - "
            f"Loss: {avg_loss:.6f} - "
            f"Recon: {avg_recon:.6f} - "
            f"Quant: {avg_quant:.6f} - "
            f"LR: {self.scheduler.get_last_lr()[0]:.6f}"
        )
        self.logger.info(log_msg)
    
    def _log_evaluation_info(self, epoch_idx, eval_time, collision_rate):
        log_msg = (
            f"Epoch {epoch_idx + 1}/{self.epochs} - "
            f"Eval Time: {eval_time:.2f}s - "
            f"Collision Rate: {collision_rate:.6f}"
        )
        self.logger.info(log_msg)
    
    def fit(self, data_loader):
        cur_eval_step = 0
        
        for epoch_idx in range(self.epochs):
            # Training phase
            train_start_time = time()
            avg_loss, avg_recon, avg_quant = self._train_epoch(data_loader, epoch_idx)
            train_end_time = time()
            
            self._log_training_info(
                epoch_idx, train_end_time - train_start_time, 
                avg_loss, avg_recon, avg_quant
            )
            
            # Evaluation phase
            if (epoch_idx + 1) % self.eval_step == 0:
                eval_start_time = time()
                collision_rate = self._valid_epoch(data_loader)
                eval_end_time = time()
                
                self._log_evaluation_info(
                    epoch_idx, eval_end_time - eval_start_time, 
                    collision_rate
                )
                
                # Save best loss checkpoint
                if avg_loss < self.best_loss:
                    self.best_loss = avg_loss
                    self._save_checkpoint(
                        epoch=epoch_idx + 1, 
                        ckpt_file=f"{self.ckpt_name}_best_loss.pth"
                    )
                
                # Save best collision checkpoint
                if collision_rate < self.best_collision_rate:
                    self.best_collision_rate = collision_rate
                    cur_eval_step = 0
                    self._save_checkpoint(
                        epoch=epoch_idx + 1, 
                        collision_rate=collision_rate,
                        ckpt_file=f"{self.ckpt_name}_best_collision.pth"
                    )
                else:
                    cur_eval_step += 1
                
                # Save regular checkpoint with queue management
                ckpt_path = self._save_checkpoint(
                    epoch_idx + 1, 
                    collision_rate=collision_rate
                )
                
                now_save = (-collision_rate, ckpt_path)
                if len(self.newest_save_queue) < self.save_limit:
                    self.newest_save_queue.append(now_save)
                    heapq.heappush(self.best_save_heap, now_save)
                else:
                    old_save = self.newest_save_queue.pop(0)
                    self.newest_save_queue.append(now_save)
                    
                    if collision_rate < -self.best_save_heap[0][0]:
                        bad_save = heapq.heappop(self.best_save_heap)
                        heapq.heappush(self.best_save_heap, now_save)
                        
                        if bad_save not in self.newest_save_queue:
                            if os.path.exists(bad_save[1]):
                                os.remove(bad_save[1])
                    
                    if old_save not in self.best_save_heap:
                        if os.path.exists(old_save[1]):
                            os.remove(old_save[1])
        
        # Save final model
        self._save_checkpoint(
            self.epochs, 
            ckpt_file=f"{self.ckpt_name}_final.pth"
        )
        
        self.logger.info(f"Training completed!")
        self.logger.info(f"Best Loss: {self.best_loss:.6f}")
        self.logger.info(f"Best Collision Rate: {self.best_collision_rate:.6f}")
        
        return self.best_loss, self.best_collision_rate