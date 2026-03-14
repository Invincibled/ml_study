import jieba
from tqdm import tqdm

from src.config import MODELS_DIR


class JiebaTokenizer:
    unk_token = '<unk>'
    def __init__(self, vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)
        self.word2index = {word: index for index, word in enumerate(vocab_list)}
        self.index2word = {index: word for index, word in enumerate(vocab_list)}
        self.unk_token_index = self.word2index[self.unk_token]

    @staticmethod
    def tokenize(text):
        return jieba.cut(text)

    def encode(self, text):
        tokens = self.tokenize(text)
        indexes = [self.word2index.get(token, self.unk_token_index) for token in tokens]
        return indexes

    @classmethod
    def build_vocab(cls, sentences, vocab_path):
        vocab = set()
        for sentence in tqdm(sentences, desc="构建词表"):
            vocab.update(jieba.lcut(sentence))

        vocab_list = [cls.unk_token] + list(vocab)
        print(f"词表大小:{len(vocab_list)}")

        # 5. 保存词表
        with open(vocab_path, "w", encoding="utf-8") as f:
            f.write("\n".join(vocab_list))

    @classmethod
    def from_vocab(cls, vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab_list = [line.strip() for line in f.readlines()]
        return cls(vocab_list)

if __name__ == '__main__':
    tokenizer = JiebaTokenizer.from_vocab( MODELS_DIR / "vocab.txt")
    print(f"词表大小:{tokenizer.vocab_size}")
    print(f"特殊符号:{tokenizer.unk_token}")
    print(f"编码:{tokenizer.encode('今天天气')}")