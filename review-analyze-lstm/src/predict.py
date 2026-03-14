import jieba
import torch
from config import MODELS_DIR
from model import ReviewAnalyzeModel
from src.tokenizer import JiebaTokenizer


def predict_batch(model, inputs):
    """

    :param model:
    :param inputs:
    :return:
    """
    model.eval()
    with torch.no_grad():
        output = model(inputs)
    return torch.sigmoid(output).tolist()


def predict(text, model, tokenizer, device):
    # 4. 处理输入
    indexes = tokenizer.encode( text)
    input_tensor = torch.tensor([indexes], dtype=torch.long)
    input_tensor = input_tensor.to(device)

    # 5. 预测逻辑
    batch_result_list = predict_batch(model, input_tensor)
    return batch_result_list[0]


def run_predict():
    print("欢迎来到输入法预测系统...")
    # 1. 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 词表
    # with open(MODELS_DIR / "vocab.txt", "r", encoding="utf-8") as f:
    #     vocab_list = [line.strip() for line in f.readlines()]
    #
    # word2index = {word: index for index, word in enumerate(vocab_list)}
    # index2word = {index: word for index, word in enumerate(vocab_list)}
    # print("此表加载成功")
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR / "vocab.txt")

    # 3. 模型
    # model = InputMethodModel(vocab_size=len(vocab_list)).to(device)
    model = ReviewAnalyzeModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "best.pt"))
    print("模型加载成功")
    print("欢迎使用情感分析模型")
    while True:
        text = input("请输入：")
        if text == "quit" or text == "q" or text == "exit":
            print("欢迎下次再来")
            break
        if text.strip() == "":
            print("输入不能为空")
            continue
        print(text)
        result = predict(text, model, tokenizer, device)
        print(result)
        if result > 0.5:
            print("是好评")
            print(f"正向（置信度：{result:.4f}）")
        else:
            print("是差评")
            print(f"负向（置信度：{1 - result:.4f}）")


if __name__ == '__main__':
    run_predict()
