import jieba
import torch
from config import MODELS_DIR
from model import InputMethodModel
from src.tokenizer import JiebaTokenizer


def predict_batch(model, inputs):
    model.eval()
    with torch.no_grad():
        output = model(inputs)
        top5_indexes = torch.topk(output, k=5).indices
        top5_indexes_list = top5_indexes.tolist()
    return top5_indexes_list

# def predict(text, model, word2index, index2word, device):
#     # 4. 处理输入
#     jieba_tokens = jieba.lcut(text)
#     indexes = [word2index.get(token, 0) for token in jieba_tokens]
#     input_tensor = torch.tensor([indexes], dtype=torch.long)
#     input_tensor = input_tensor.to(device)
#
#     # 5. 预测逻辑
#     top5_indexes_list = predict_batch(model, input_tensor)
#     top5_tokens = [index2word[index] for index in top5_indexes_list[0]]
#     return top5_tokens

def predict(text, model, tokenizer, device):
    # 4. 处理输入
    indexes = tokenizer.encode( text)
    input_tensor = torch.tensor([indexes], dtype=torch.long)
    input_tensor = input_tensor.to(device)

    # 5. 预测逻辑
    top5_indexes_list = predict_batch(model, input_tensor)
    top5_tokens = [tokenizer.index2word[index] for index in top5_indexes_list[0]]
    return top5_tokens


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
    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "best.pth"))
    print("模型加载成功")

    input_history = ''
    while True:
        text = input("请输入：")
        if text == "quit" or text == "q" or text == "exit":
            print("欢迎下次再来")
            break
        if text.strip() == "":
            print("输入不能为空")
            continue
        print(text)
        input_history += text
        print("输入历史：", input_history)
        # top5_tokens = predict(input_history, model, word2index, index2word, device)
        top5_tokens = predict(input_history, model, tokenizer, device)
        print(top5_tokens)


if __name__ == '__main__':
    run_predict()
