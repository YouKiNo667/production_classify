import time
from dataclasses import dataclass
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    BertForSequenceClassification,
    DataCollatorWithPadding,
    set_seed,
)

from configuration import config
from preprocess.dataset import get_dataset


@dataclass
class TrainingConfig:
    epochs: int = 10
    learning_rate: float = 5e-5
    batch_size: int = 16
    save_dir: str = './models'
    log_dir: str = './logs'
    save_steps: int = 1000
    early_stop_patience: int = 3
    early_stop_metric: str = 'loss'
    use_amp: bool = True
    seed: int = 42


def compute_metric(predictions, labels) -> dict:
    return {
        'accuracy': accuracy_score(labels, predictions),
        'f1': f1_score(labels, predictions, average='weighted'),
    }


class Trainer:
    """训练类"""

    def __init__(self,
                 device,
                 model,
                 valid_dataset,
                 collate_fn,
                 compute_metric_fn,
                 train_dataset=None,
                 training_config: TrainingConfig | None = None):
        self.device = device
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        self.collate_fn = collate_fn
        self.compute_metric = compute_metric_fn
        self.training_config = training_config or TrainingConfig()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.training_config.learning_rate
        )
        self.step = 0
        self.best_score = -float('inf')
        self.early_stop_count = 0

        self.writer = None
        if train_dataset is not None:
            log_dir = Path(self.training_config.log_dir) / time.strftime('%Y-%m-%d_%H-%M-%S')
            self.writer = SummaryWriter(str(log_dir))

        self.scaler = torch.amp.GradScaler(
            device='cuda',
            enabled=self.training_config.use_amp and self.device.type == 'cuda',
        )

    def _get_dataloader(self, dataset, shuffle: bool = False) -> DataLoader:
        dataset.set_format(type='torch')
        generator = None
        if shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.training_config.seed)
        return DataLoader(
            dataset,
            batch_size=self.training_config.batch_size,
            shuffle=shuffle,
            collate_fn=self.collate_fn,
            generator=generator,
        )

    def train(self):
        """训练"""
        checkpoint = self._load_checkpoint()
        start_epoch = 1
        start_batch = 0
        if checkpoint and 'batch_index' in checkpoint:
            start_epoch = checkpoint.get('epoch', 1)
            start_batch = checkpoint.get('batch_index', 0)

        dataloader = self._get_dataloader(self.train_dataset, shuffle=True)
        for epoch in range(start_epoch, 1 + self.training_config.epochs):
            for batch_index, inputs in enumerate(
                tqdm(dataloader, desc=f'Epoch:{epoch}'), start=1
            ):
                if epoch == start_epoch and batch_index <= start_batch:
                    continue

                self.step += 1
                loss = self._train_one_step(inputs)

                if self.step % self.training_config.save_steps != 0:
                    continue

                tqdm.write(f'Epoch:{epoch}, Loss:{loss:.4f}, Step:{self.step}')
                if self.writer is not None:
                    self.writer.add_scalar('train/loss', loss, self.step)

                metrics = self.evaluate()
                metrics_str = ' | '.join(f'{k}:{v:.4f}' for k, v in metrics.items())
                tqdm.write(f'Evaluation: {metrics_str}')

                if self.writer is not None:
                    for name, value in metrics.items():
                        self.writer.add_scalar(f'eval/{name}', value, self.step)

                if self._should_stop(metrics):
                    tqdm.write('早停')
                    if self.writer is not None:
                        self.writer.close()
                    return

                self._save_checkpoint(epoch=epoch, batch_index=batch_index)

        if self.writer is not None:
            self.writer.close()

    def _train_one_step(self, inputs) -> float:
        self.model.train()
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        amp_enabled = self.training_config.use_amp and self.device.type == 'cuda'
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            outputs = self.model(**inputs)
            loss = outputs.loss

        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        return loss.item()

    def evaluate(self) -> dict:
        """验证评估"""
        self.model.eval()

        total_loss = 0.0
        all_predictions = []
        all_labels = []

        dataloader = self._get_dataloader(self.valid_dataset, shuffle=False)
        for inputs in tqdm(dataloader, desc='Evaluation'):
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model(**inputs)

            total_loss += outputs.loss.item()
            all_predictions.extend(torch.argmax(outputs.logits, dim=-1).tolist())
            all_labels.extend(inputs['labels'].tolist())

        metrics = self.compute_metric(all_predictions, all_labels)
        return {'loss': total_loss / len(dataloader), **metrics}

    def _should_stop(self, metrics: dict) -> bool:
        """早停判断"""
        metric = metrics[self.training_config.early_stop_metric]
        score = -metric if self.training_config.early_stop_metric == 'loss' else metric
        if score > self.best_score:
            self.early_stop_count = 0
            self.best_score = score
            tqdm.write('保存模型')
            save_dir = Path(self.training_config.save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(save_dir)
            return False

        self.early_stop_count += 1
        return self.early_stop_count >= self.training_config.early_stop_patience

    def _save_checkpoint(self, epoch: int, batch_index: int):
        """
        保存检查点：模型权重、step、epoch/batch、优化器状态、缩放因子、
        最优分数和早停计数。
        """
        checkpoint_dir = Path(self.training_config.save_dir) / 'checkpoint'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            'model': self.model.state_dict(),
            'step': self.step,
            'epoch': epoch,
            'batch_index': batch_index,
            'optimizer': self.optimizer.state_dict(),
            'scaler': self.scaler.state_dict(),
            'best_score': self.best_score,
            'counter': self.early_stop_count,
        }
        torch.save(checkpoint, checkpoint_dir / 'checkpoint.pt')

    def _load_checkpoint(self):
        path = Path(self.training_config.save_dir) / 'checkpoint' / 'checkpoint.pt'
        if not path.exists():
            tqdm.write('没有检查点，重新开始训练')
            return None

        tqdm.write('发现检查点，继续训练')
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint['model'])
        self.step = checkpoint['step']
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scaler.load_state_dict(checkpoint['scaler'])
        self.best_score = checkpoint['best_score']
        # 旧检查点没有 epoch/batch_index，续训时给一轮完整的早停容错
        self.early_stop_count = (
            checkpoint['counter'] if 'batch_index' in checkpoint else 0
        )
        return checkpoint


def train():
    training_config = TrainingConfig(
        save_dir=config.SAVE_MODELS_DIR,
        log_dir=config.LOGS_DIR,
    )
    set_seed(training_config.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(config.SAVE_MODELS_DIR / 'labels.txt', 'r', encoding='utf-8') as f:
        all_labels = f.read().splitlines()

    id2label = {index: label for index, label in enumerate(all_labels)}
    label2id = {label: index for index, label in enumerate(all_labels)}

    model = BertForSequenceClassification.from_pretrained(
        config.PRETRAINED_DIR / 'bert-base-chinese',
        num_labels=len(all_labels),
        id2label=id2label,
        label2id=label2id,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config.PRETRAINED_DIR / 'bert-base-chinese'
    )

    trainer = Trainer(
        device=device,
        model=model,
        train_dataset=get_dataset('train'),
        valid_dataset=get_dataset('valid'),
        collate_fn=DataCollatorWithPadding(
            tokenizer=tokenizer, padding=True, return_tensors='pt'
        ),
        compute_metric_fn=compute_metric,
        training_config=training_config,
    )
    trainer.train()


if __name__ == '__main__':
    train()
