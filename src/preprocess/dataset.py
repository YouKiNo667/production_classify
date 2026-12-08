from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding , AutoTokenizer

from configuration import config


def get_dataset(type = 'train'):
    """数据集"""
    path = str(config.PROCESSED_DATA_DIR / type)
    return load_from_disk(path)


def get_dataloader(tokenizer, type="train", shuffle=True):
    path = str(config.PROCESSED_DATA_DIR / type)
    dataset = load_from_disk(path)
    dataset.set_format(type='torch')

    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer,
                                         padding=True,
                                         return_tensors='pt')

    return DataLoader(dataset, shuffle=shuffle,
                      batch_size=16,
                      collate_fn=collate_fn)

if __name__ == '__main__':
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR / 'bert-base-chinese')
    train_loader = get_dataloader(tokenizer,'train')

    for batch in train_loader:
        for k,v in batch.items():
            print(k,v)
        break