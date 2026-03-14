import jieba
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from config import RAW_DATA_DIR, SEQ_LEN
import pandas as pd
from config import MODELS_DIR, PROCESSED_DATA_DIR
from src.tokenizer import JiebaTokenizer


# def build_dataset(sentences, word2index):
#     indexed_sentences = [[word2index.get(token, 0) for token in jieba.lcut(sentence)] for sentence in
#                                sentences]
#
#     dataset = []
#     for sentence in tqdm(indexed_sentences, desc="构建数据集"):
#         for i in range(len(sentence) - SEQ_LEN):
#             input = sentence[i:i + SEQ_LEN]
#             target = sentence[i + SEQ_LEN]
#             dataset.append({"input": input, "target": target})
#     print(dataset[0:3])
#     print(f"集大小:{len(dataset)}")
#     return dataset

def build_dataset(sentences, tokenizer):
    indexed_sentences = [tokenizer.encode( sentence) for sentence in sentences]


    dataset = []
    for sentence in tqdm(indexed_sentences, desc="构建数据集"):
        for i in range(len(sentence) - SEQ_LEN):
            input = sentence[i:i + SEQ_LEN]
            target = sentence[i + SEQ_LEN]
            dataset.append({"input": input, "target": target})
    print(dataset[0:3])
    print(f"集大小:{len(dataset)}")
    return dataset

def process():
    print("开始处理数据....")
    df = pd.read_json(RAW_DATA_DIR / "synthesized_.jsonl", lines=True, orient="records", encoding="utf-8").sample(frac=0.01)

    sentences = []

    for dialog in df["dialog"]:
        for sentence in dialog:
            sentences.append(sentence.split("：")[1])

    print(f"句子总数:{len( sentences)}")

    # 3划分数据集
    train_sentences , test_sentences = train_test_split(sentences, test_size=0.2)

    # 4. 构建词表
    # vocab = set()
    # for sentence in tqdm(train_sentences, desc="构建词表"):
    #     vocab.update(jieba.lcut(sentence))
    #
    # vocab_list = ['<unk>'] + list(vocab)
    # print(f"词表大小:{len(vocab_list)}")
    #
    # # 5. 保存词表
    # with open(MODELS_DIR / "vocab.txt", "w", encoding="utf-8") as f:
    #     f.write("\n".join(vocab_list))
    JiebaTokenizer.build_vocab(train_sentences, MODELS_DIR / "vocab.txt")

    # 6. 构建训练集
    # word2index = {word: index for index, word in enumerate(vocab_list)}
    tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR / "vocab.txt")
    # train_dataset = build_dataset(train_sentences, word2index)
    train_dataset = build_dataset(train_sentences, tokenizer)
    # 7. 保存训练集
    pd.DataFrame(train_dataset).to_json(PROCESSED_DATA_DIR / "train.jsonl", orient="records", lines=True)

    # 8. 构建测试集
    # test_dataset = build_dataset(test_sentences, word2index)
    test_dataset = build_dataset(test_sentences, tokenizer)
    # 9. 保存测试集
    pd.DataFrame(test_dataset).to_json(PROCESSED_DATA_DIR / "test.jsonl", orient="records", lines=True)

    print("数据处理完成.....")



if __name__ == '__main__':
    process()