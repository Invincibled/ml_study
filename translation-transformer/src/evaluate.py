import torch
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

from config import MODELS_DIR
from model import TranslationModel
from dataset import get_dataloader
from src.predict import predict_batch
from src.tokenizer import ChineseTokenizer
from src.tokenizer import EnglishTokenizer


def evaluate(model, dataloader, device, en_tokenizer):
    predictions = []
    references = []
    for inputs, targets in tqdm(dataloader, desc="评估"):
        inputs = inputs.to(device)
        targets = targets.tolist()

        batch_result = predict_batch(model, inputs, en_tokenizer)
        predictions.extend(batch_result)

        references.extend([[target[1: target.index(en_tokenizer.eos_token_index)]] for target in targets])
        # references.extend([[target] for target in targets])

    return corpus_bleu(references, predictions)


def run_evaluate():
    # 1. 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 词表
    # with open(MODELS_DIR
    # / "vocab.txt", "r", encoding="utf-8") as f:
    #     vocab_list = [line.strip() for line in f.readlines()]
    # print("此表加载成功")
    zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / "zh_vocab.txt")
    en_tokenizer = EnglishTokenizer.from_vocab(MODELS_DIR / "en_vocab.txt")

    # 3. 模型
    # model = InputMethodModel(vocab_size=len(vocab_list)).to(device)
    model = TranslationModel(zh_tokenizer.vocab_size, en_tokenizer.vocab_size, zh_tokenizer.pad_token_index, en_tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "best.pt"))
    print("模型加载成功")

    # 4 测试集
    test_dataset = get_dataloader(train=False)

    # 5. 评估
    bleu = evaluate(model, test_dataset, device, en_tokenizer)
    print(f"bleu:{bleu}")


if __name__ == '__main__':
    run_evaluate()
