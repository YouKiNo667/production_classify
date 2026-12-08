import torch
from transformers import AutoTokenizer, BertForSequenceClassification

from configuration import config


class Predictor:
    """预测"""

    def __init__(self, device, model, tokenizer):
        """初始化"""
        self.device = device
        self.model = model.to(device)
        self.tokenizer = tokenizer

    def predict(self, text: str | list) -> str | list:
        """预测"""
        is_str = isinstance(text, str)
        if is_str:
            text = [text]

        inputs = self.tokenizer(
            text, truncation=True, padding=True, return_tensors='pt'
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        self.model.eval()
        with torch.inference_mode():
            outputs = self.model(**inputs)

        predictions = torch.argmax(outputs.logits, dim=-1)
        result = [
            self.model.config.id2label[prediction]
            for prediction in predictions.tolist()
        ]
        return result[0] if is_str else result


def predict(text: str | list | None = None):
    """命令行预测入口"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BertForSequenceClassification.from_pretrained(config.SAVE_MODELS_DIR)
    tokenizer = AutoTokenizer.from_pretrained(
        config.PRETRAINED_DIR / 'bert-base-chinese'
    )

    predictor = Predictor(device=device, model=model, tokenizer=tokenizer)

    if text is None:
        text = [
            '诺优能较大婴儿配方奶粉2段6-12月900g新老包装随机',
            '105克旺旺仙贝',
            '滋源无患子控油清爽护发素265ml',
        ]

    result = predictor.predict(text)
    if isinstance(result, list):
        for item in result:
            print(item)
    else:
        print(result)
    return result


if __name__ == '__main__':
    predict()
