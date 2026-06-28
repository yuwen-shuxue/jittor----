from collections import defaultdict
from jittor import optim
from typing import Dict, List, Optional
from tqdm import tqdm

import glob
import jittor as jt
import os
import re

from ..data.asset import Asset
from ..data.dataset import PCDatasetModule
from ..model.spec import ModelSpec

def _get_item(x):
    if isinstance(x, jt.Var):
        return x.item()
    return x

def get_optimizer(optimizer_config, model):
    __target__ = optimizer_config.pop('__target__')
    MAPPING = {
        'sgd': optim.SGD,
        'adam': optim.Adam,
    }
    if __target__ not in MAPPING:
        raise ValueError(f"unsupported optimizer: {__target__}")
    OptimizerClass = MAPPING[__target__]
    params = [p for p in model.parameters() if not p.is_stop_grad()]
    if len(params) == 0:
        raise ValueError("optimizer received no trainable parameters")
    optimizer = OptimizerClass(params, **optimizer_config)
    return optimizer

class DummyWriter():
    
    def __init__(self):
        pass
    
    def write(self, batch, prediction: List[Dict], dataset_module: Optional[PCDatasetModule]=None):
        pass

class DummySystem():
    
    def __init__(
        self,
        dataset_module: PCDatasetModule,
        model: ModelSpec,
        loss_config=None,
        optimizer_config=None,
        trainer_config=None,
        writer: Optional[DummyWriter]=None,

        ckpt_save_dir: str="experiments",
        ckpt_save_name: str="checkpoint",

        # --- robustness / scaling knobs (all optional, safe defaults) ---
        auto_resume: bool=True,      # on start, continue from the newest valid checkpoint
        keep_last_ckpt: int=0,       # >0: keep only the newest N model checkpoints (0 = keep all)
        ema_decay: float=0.0,        # >0: maintain an EMA-of-weights copy and save it each epoch
        save_every_iters: int=0,     # >0: also overwrite checkpoint_latest.pkl every N iters (heartbeat)
        **_ignored,                  # tolerate unknown system-config keys instead of crashing
    ):
        self.dataset_module = dataset_module
        self.model = model
        self.loss_config = loss_config
        self.ckpt_save_dir = ckpt_save_dir
        self.ckpt_save_name = ckpt_save_name
        self.writer = writer
        if trainer_config is None:
            trainer_config = {}
        self.epochs = trainer_config.get('epochs', 1)
        self.start_epoch = trainer_config.get('start_epoch', 0)

        self.auto_resume = bool(auto_resume)
        self.keep_last_ckpt = int(keep_last_ckpt)
        self.ema_decay = float(ema_decay)
        self.save_every_iters = int(save_every_iters)
        self._ema = None
        self._ema_failed = False
        if _ignored:
            print(f"\033[33m[system] ignoring unknown config keys: {list(_ignored.keys())}\033[0m")

        if optimizer_config is not None and model is not None:
            self.optimizer = get_optimizer(optimizer_config, model)
        else:
            self.optimizer = None

        self._validation_loss = defaultdict(list)

    # ----------------------------------------------------------------------
    # Checkpointing / resume / EMA. Everything here is defensive: an auxiliary
    # failure must never crash the (unattended) training loop. The plain
    # per-epoch model save is the proven safety net; extras are best-effort.
    # ----------------------------------------------------------------------
    def _model_save_atomic(self, path):
        """jittor model.save, but tmp+replace so a crash mid-write can't corrupt it."""
        tmp = path + ".tmp"
        self.model.save(tmp)
        if not os.path.exists(tmp) and os.path.exists(tmp + ".pkl"):
            tmp = tmp + ".pkl"
        os.replace(tmp, path)

    def _ckpt_path(self, epoch):
        return os.path.join(self.ckpt_save_dir, f"{self.ckpt_save_name}_{epoch}.pkl")

    def _find_latest_epoch(self):
        """newest epoch E for which checkpoint_E.pkl exists (ignores *_ema_*.pkl)."""
        pat = os.path.join(self.ckpt_save_dir, f"{self.ckpt_save_name}_*.pkl")
        rgx = re.compile(rf"^{re.escape(self.ckpt_save_name)}_(\d+)\.pkl$")
        best = -1
        for p in glob.glob(pat):
            m = rgx.match(os.path.basename(p))
            if m:
                best = max(best, int(m.group(1)))
        return best

    def _try_resume(self):
        """Load the newest valid checkpoint. Returns its epoch, or None if none/failed.
        Optimizer is intentionally rebuilt fresh (fixed-lr Adam, no schedule -> safe)."""
        try:
            e = self._find_latest_epoch()
            while e >= 0:
                path = self._ckpt_path(e)
                try:
                    self.model.load(path)
                    return e
                except Exception as ex:
                    print(f"\033[33m[resume] checkpoint_{e} failed to load ({ex}); trying older\033[0m")
                    e -= 1
        except Exception as ex:
            print(f"\033[33m[resume] disabled due to error: {ex}\033[0m")
        return None

    def _ema_init(self):
        if self.ema_decay <= 0 or self.model is None:
            return
        try:
            self._ema = {n: p.detach().clone() for n, p in self.model.named_parameters()}
            self._ema_failed = False
            print(f"[ema] enabled, decay={self.ema_decay}")
        except Exception as ex:
            print(f"\033[33m[ema] init failed, disabling: {ex}\033[0m")
            self._ema, self._ema_failed = None, True

    def _ema_update(self):
        if self._ema is None or self._ema_failed:
            return
        try:
            d = self.ema_decay
            for n, p in self.model.named_parameters():
                self._ema[n].assign(self._ema[n] * d + p.detach() * (1.0 - d))
        except Exception as ex:
            print(f"\033[33m[ema] update failed, disabling: {ex}\033[0m")
            self._ema, self._ema_failed = None, True

    def _ema_save(self, epoch):
        if self._ema is None or self._ema_failed:
            return
        try:
            backup = {n: p.detach().clone() for n, p in self.model.named_parameters()}
            for n, p in self.model.named_parameters():
                p.assign(self._ema[n])
            self._model_save_atomic(os.path.join(self.ckpt_save_dir, f"{self.ckpt_save_name}_ema_{epoch}.pkl"))
            for n, p in self.model.named_parameters():
                p.assign(backup[n])
        except Exception as ex:
            print(f"\033[33m[ema] save failed (continuing): {ex}\033[0m")

    def _cleanup_old_ckpts(self, epoch):
        if self.keep_last_ckpt <= 0:
            return
        try:
            for e in range(0, epoch - self.keep_last_ckpt + 1):
                for name in (f"{self.ckpt_save_name}_{e}.pkl", f"{self.ckpt_save_name}_ema_{e}.pkl"):
                    p = os.path.join(self.ckpt_save_dir, name)
                    if os.path.exists(p):
                        os.remove(p)
        except Exception as ex:
            print(f"\033[33m[ckpt] cleanup failed (continuing): {ex}\033[0m")

    def _save_checkpoint(self, epoch):
        os.makedirs(self.ckpt_save_dir, exist_ok=True)
        path = self._ckpt_path(epoch)
        # primary safety net (proven format, used by predict): never let it crash training
        try:
            self._model_save_atomic(path)
        except Exception as ex:
            print(f"\033[33m[ckpt] atomic save failed ({ex}); falling back to direct save\033[0m")
            try:
                self.model.save(path)  # original proven call
            except Exception as ex2:
                print(f"\033[31m[ckpt] CRITICAL: could not save checkpoint_{epoch}: {ex2}\033[0m")
                return
        # extras: best-effort
        self._ema_save(epoch)
        self._cleanup_old_ckpts(epoch)
    
    def forward(self, batch, validate: bool=False): # return loss sum
        loss_dict = self.model.training_step(batch)
        assert isinstance(loss_dict, dict), "loss_dict must be a dict containing loss/metrics"
        assert self.loss_config is not None, "do not have loss_confing"
        loss_sum = 0.
        if validate:
            assets: List[Asset] = [a for a in batch['asset']]
            cls = assets[0].cls # guaranteed to be the same cls in dataloader
            for name in loss_dict:
                assert name in self.loss_config, f'unspecified loss {name}'
                self._validation_loss[f"val/{cls}_{name}"].append(_get_item(loss_dict[name]))
                loss_sum += self.loss_config[name] * loss_dict[name]
            self._validation_loss[f"val/{cls}_loss_sum"].append(_get_item(loss_sum))
            # TODO: log
            # self.log('val/loss_sum', loss_sum, prog_bar=True, logger=True, sync_dist=True, batch_size=len(assets))
        else:
            for name in loss_dict:
                assert name in self.loss_config, f"unspecified loss name: `{name}`"
                if self.loss_config[name] > 0:
                    loss_sum += self.loss_config[name] * loss_dict[name]
            loss_dict['loss_sum'] = loss_sum
            # TODO: log
            # # add train prefix to loss_dict
            # prefixed_loss_dict = {f"train/{k}": v for k, v in loss_dict.items()}
            # d = dict(sorted(prefixed_loss_dict.items()))
        if not isinstance(loss_sum, jt.Var):
            return jt.array(loss_sum)
        return loss_sum
    
    def on_train_epoch_start(self):
        pass
    
    def on_train_batch_start(self):
        pass
    
    def training_step(self, batch):
        return self.forward(batch, validate=False)
    
    def on_train_batch_end(self):
        pass
    
    def on_train_epoch_end(self):
        pass
    
    def on_validation_epoch_start(self):
        self._validation_loss = defaultdict(list)
    
    def on_validation_batch_start(self):
        pass
    
    def validation_step(self, batch):
        assert self.loss_config is not None, "do not have loss_confing"
        return self.forward(batch, validate=True)
    
    def on_validation_batch_end(self):
        pass
    
    def on_validation_epoch_end(self):
        pass
    
    def on_before_optimizer_step(self, optimizer):
        pass
    
    def on_predict_epoch_start(self):
        pass
    
    def on_predict_batch_start(self):
        pass
    
    def predict_step(self, batch, batch_idx, dataloader_idx=None):
        return self.model.predict_step(batch)
    
    def on_predict_batch_end(self):
        pass
    
    def on_predict_epoch_end(self):
        pass
    
    def train(self):
        assert self.optimizer is not None, "optimizer is None, cannot train"
        self.model.set_predict(False)

        # target_end = the originally-planned final epoch (exclusive); stays fixed
        # across crashes/resumes so we never over- or under-train.
        target_end = self.start_epoch + self.epochs
        begin = self.start_epoch
        if self.auto_resume:
            resumed = self._try_resume()
            if resumed is not None:
                begin = resumed + 1
                print(f"\033[92m[resume] loaded {self.ckpt_save_name}_{resumed}, continuing at epoch {begin}/{target_end - 1}\033[0m")
        if begin >= target_end:
            print(f"\033[92m[resume] already trained through epoch {begin - 1} >= target {target_end - 1}; nothing to do\033[0m")
            return
        self._ema_init()  # init EMA from current (possibly resumed) weights

        for epoch in range(begin, target_end):
            self.model.train()
            self.on_train_epoch_start()
            train_dataloader = self.dataset_module.train_dataloader()
            assert train_dataloader is not None, "train_dataloader is None"
            pbar = tqdm(train_dataloader, total=len(train_dataloader)//train_dataloader.batch_size) # type: ignore
            for it, batch in enumerate(pbar):
                self.on_train_batch_start()
                loss = self.training_step(batch)
                self.optimizer.zero_grad()
                self.optimizer.backward(loss)
                pbar.set_description(f"Epoch {epoch}, Loss: {_get_item(loss)}")
                dbg = getattr(self.model, "_last_cover_loss_debug", None)
                dbg_batches = int(getattr(self.model, "model_config", {}).get("cover_loss_debug_batches", 0))
                dbg_seen = int(getattr(self.model, "_cover_loss_debug_seen", 0))
                if dbg is not None and dbg_seen < dbg_batches:
                    base_loss, cover_loss, total_loss, cover_weight = dbg
                    weighted_cover = cover_weight * cover_loss
                    ratio = weighted_cover / (total_loss + 1e-12)
                    print(f"[cover_loss] epoch={epoch} iter={it} base={_get_item(base_loss):.6g} "
                          f"cover={_get_item(cover_loss):.6g} w={cover_weight:g} "
                          f"total={_get_item(total_loss):.6g} ratio={_get_item(ratio):.4f}", flush=True)
                    self.model._cover_loss_debug_seen = dbg_seen + 1
                self.on_before_optimizer_step(self.optimizer)
                self.optimizer.step()
                self._ema_update()
                if self.save_every_iters > 0 and (it + 1) % self.save_every_iters == 0:
                    try:
                        self._model_save_atomic(os.path.join(self.ckpt_save_dir, f"{self.ckpt_save_name}_latest.pkl"))
                    except Exception as ex:
                        print(f"\033[33m[ckpt] heartbeat save failed (continuing): {ex}\033[0m")
                self.on_train_batch_end()
            self.on_train_epoch_end()

            self.model.eval()
            validate_dataloader = self.dataset_module.validate_dataloader()
            if validate_dataloader is not None:
                self.on_validation_epoch_start()
                if isinstance(validate_dataloader, dict):
                    for name, dataloader in validate_dataloader.items():
                        pbar = tqdm(dataloader, total=len(dataloader)//dataloader.batch_size)
                        for batch in pbar:
                            self.on_validation_batch_start()
                            loss = self.validation_step(batch)
                            pbar.set_description(f"Epoch {epoch}, Validate {name}, Loss: {_get_item(loss)}")
                            self.on_validation_batch_end()
                else:
                    pbar = tqdm(validate_dataloader, total=len(validate_dataloader)//validate_dataloader.batch_size)
                    for batch in pbar:
                        self.on_validation_batch_start()
                        loss = self.validation_step(batch)
                        pbar.set_description(f"Epoch {epoch}, Validate, Loss: {_get_item(loss)}")
                        self.on_validation_batch_end()
                self.on_validation_epoch_end()

            self._save_checkpoint(epoch)
    
    def predict(self):
        # only iterate once
        self.model.set_predict(True)
        self.model.eval()
        self.on_predict_epoch_start()
        predict_dataloader = self.dataset_module.predict_dataloader()
        assert predict_dataloader is not None, "predict_dataloader is None"
        if not isinstance(predict_dataloader, dict):
            predict_dataloader = {"predict": predict_dataloader}
        for dataloader_name, dataloader in predict_dataloader.items():
            pbar = tqdm(dataloader, total=len(dataloader)//dataloader.batch_size) # type: ignore
            for batch_idx, batch in enumerate(pbar):
                self.on_predict_batch_start()
                output = self.predict_step(batch, batch_idx)
                if self.writer is not None:
                    self.writer.write(batch, output, dataset_module=self.dataset_module)
                pbar.set_description(f"Predicting {dataloader_name}, Batch {batch_idx}")
