import jieba
from jieba import tokenize
from nltk import TreebankWordTokenizer, TreebankWordDetokenizer
from tqdm import tqdm

from config import MODELS_DIR, SEQ_LEN


class BaseTokenizer:
    unk_token = '<unk>'
    pad_token = '<pad>'
    sos_token = '<sos>'
    eos_token = '<eos>'

    def __init__(self, vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)
        self.word2index = {word: index for index, word in enumerate(vocab_list)}
        self.index2word = {index: word for index, word in enumerate(vocab_list)}
        self.unk_token_index = self.word2index[self.unk_token]
        self.pad_token_index = self.word2index[self.pad_token]
        self.sos_token_index = self.word2index[self.sos_token]
        self.eos_token_index = self.word2index[self.eos_token]

    @classmethod
    def tokenize(cls, text) -> list[str]:
        pass

    def encode(self, text, add_sos_eos=False):
        tokens = self.tokenize(text)
        if add_sos_eos:
            tokens = [self.sos_token] + tokens + [self.eos_token]
        indexes = [self.word2index.get(token, self.unk_token_index) for token in tokens]
        return indexes

    @classmethod
    def build_vocab(cls, sentences, vocab_path):
        vocab_set = set()
        for sentence in tqdm(sentences, desc="构建词表"):
            vocab_set.update(cls.tokenize(sentence))

        vocab_list = [cls.pad_token, cls.unk_token, cls.sos_token, cls.eos_token] + [ word for word in vocab_set if word.strip() != ""]
        print(f"词表大小:{len(vocab_list)}")

        # 5. 保存词表
        with open(vocab_path, "w", encoding="utf-8") as f:
            f.write("\n".join(vocab_list))

    @classmethod
    def from_vocab(cls, vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab_list = [line.strip() for line in f.readlines()]
        return cls(vocab_list)


class ChineseTokenizer(BaseTokenizer):
    @classmethod
    def tokenize(cls, text) -> list[str]:
        return list(text)




class EnglishTokenizer(BaseTokenizer):
    tokenizer = TreebankWordTokenizer()
    detokenizer = TreebankWordDetokenizer()
    @classmethod
    def tokenize(cls, text) -> list[str]:
        return cls.tokenizer.tokenize(text)

    def decode(self, indexes):
        tokens = [self.index2word[index] for index in indexes]
        return self.detokenizer.detokenize(tokens)
    # def decode(self, indexes):
    #     # 处理可能的嵌套列表
    #     if len(indexes) > 0 and isinstance(indexes[0], list):
    #         indexes = indexes[0]
    #     tokens = [self.index2word[index] for index in indexes]
    #     return self.detokenizer.detokenize(tokens)


if __name__ == '__main__':
    pass
