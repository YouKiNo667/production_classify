import torch
from transformers import AutoTokenizer, BertForSequenceClassification, DataCollatorWithPadding

from configuration import config
from preprocess.dataset import get_dataset
from runner.train import TrainingConfig, Trainer, compute_metric


def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = BertForSequenceClassification.from_pretrained(config.SAVE_MODELS_DIR)
    tokenizer = AutoTokenizer.from_pretrained(
        config.PRETRAINED_DIR / 'bert-base-chinese'
    )

    trainer = Trainer(
        device=device,
        model=model,
        valid_dataset=get_dataset('test'),
        collate_fn=DataCollatorWithPadding(
            tokenizer=tokenizer, padding=True, return_tensors='pt'
        ),
        compute_metric_fn=compute_metric,
        training_config=TrainingConfig(
            save_dir=config.SAVE_MODELS_DIR, log_dir=config.LOGS_DIR
        ),
    )
    return trainer.evaluate()


if __name__ == '__main__':
    print(evaluate())
