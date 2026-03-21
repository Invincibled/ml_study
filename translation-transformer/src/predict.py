import torch
from config import MODELS_DIR, MAX_SEQ_LENGTH
from model import TranslationModel
from tokenizer import ChineseTokenizer, EnglishTokenizer


def predict_batch(model, inputs, en_tokenizer):
    """

    :param en_tokenizer:
    :param model:
    :param inputs:
    :return:
    """
    model.eval()
    with torch.no_grad():
        src_pad_mask = (inputs == model.zh_embedding.padding_idx)
        memory = model.encode( inputs, src_pad_mask )

        # 解码
        batch_size = inputs.shape[0]
        device = inputs.device

        # decoder_hidden.shape: [1, batch_size, hidden_size]
        decoder_input = torch.full([batch_size, 1], en_tokenizer.sos_token_index, device=device)
        # decoder_input.shape: [batch_size, 1]

        #
        generated = []
        is_finished = torch.full([batch_size], False, device=device)
        # 自回归生成
        for i in range(MAX_SEQ_LENGTH):
            # 解码
            tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_input.shape[1])
            decoder_output = model.decode(decoder_input, memory, tgt_mask, src_pad_mask)

            # 保存预测结果
            next_token_indexes = torch.argmax(decoder_output[:, -1, :], dim=-1, keepdim=True)
            generated.append(next_token_indexes)
            # 更新输入
            decoder_input = torch.cat([decoder_input, next_token_indexes], dim=-1)
            # 判断是否应该结束
            is_finished |= next_token_indexes.squeeze(1) == en_tokenizer.eos_token_index

            if is_finished.all():
                break
        # 整理预测结果形状
        generated_tensor = torch.cat(generated, dim=1)
        generated_list = generated_tensor.tolist()
        # 去掉eos之后的内容
        for index, sentence in enumerate(generated_list):
            if en_tokenizer.eos_token_index in sentence:
                eos_pos = sentence.index(en_tokenizer.eos_token_index)
                generated_list[index] = sentence[:eos_pos]

    return generated_list


def predict(text, model, zh_tokenizer, en_tokenizer, device):
    # 4. 处理输入
    indexes = zh_tokenizer.encode(text)
    input_tensor = torch.tensor([indexes], dtype=torch.long)
    input_tensor = input_tensor.to(device)

    # 5. 预测逻辑
    batch_result = predict_batch(model, input_tensor, en_tokenizer)
    return en_tokenizer.decode(batch_result[0])


def run_predict():
    print("欢迎来到输入法预测系统...")
    # 1. 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # with open(MODELS_DIR / "vocab.txt", "r", encoding="utf-8") as f:
    #     vocab_list = [line.strip() for line in f.readlines()]
    #
    # word2index = {word: index for index, word in enumerate(vocab_list)}
    # index2word = {index: word for index, word in enumerate(vocab_list)}
    # print("此表加载成功")
    # 2. 分词器
    zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / "zh_vocab.txt")
    en_tokenizer = EnglishTokenizer.from_vocab(MODELS_DIR / "en_vocab.txt")

    # 3. 模型
    model = TranslationModel(zh_tokenizer.vocab_size, en_tokenizer.vocab_size, zh_tokenizer.pad_token_index,
                             en_tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "best.pt"))
    print("模型加载成功")
    print("欢迎使用中英翻译模型")
    while True:
        text = input("请输入中文：")
        if text == "quit" or text == "q" or text == "exit":
            print("欢迎下次再来")
            break
        if text.strip() == "":
            print("输入不能为空")
            continue
        print("中文:" + text)
        result = predict(text, model, zh_tokenizer, en_tokenizer, device)
        print("英文: " + result)


if __name__ == '__main__':
    run_predict()
