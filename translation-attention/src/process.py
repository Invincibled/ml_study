import pandas as pd
from sklearn.model_selection import train_test_split

from config import RAW_DATA_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from src.tokenizer import ChineseTokenizer, EnglishTokenizer


def process():
    print('Processing...')
    # df = pd.read_csv(RAW_DATA_DIR / 'cmn.txt', sep='\t',header=None, usecols=[0,1], names=['en', 'zh'],encoding='utf-8').dropna().sample(frac=0.1)
    df = pd.read_csv(RAW_DATA_DIR / 'cmn.txt', sep='\t',header=None, usecols=[0,1], names=['en', 'zh'],encoding='utf-8').dropna()
    print(df.head())
    #分层划分训练集和测试集
    train_df, test_df =  train_test_split(df, test_size=0.2)
    # 构建词表
    ChineseTokenizer.build_vocab(train_df['zh'].tolist(), MODELS_DIR / "zh_vocab.txt")
    EnglishTokenizer.build_vocab(train_df['en'].tolist(), MODELS_DIR / "en_vocab.txt")

    # 构建tokenizer
    zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / "zh_vocab.txt")
    en_tokenizer = EnglishTokenizer.from_vocab(MODELS_DIR / "en_vocab.txt")

    # 构建训练集
    train_df['zh'] = train_df['zh'].apply(lambda x: zh_tokenizer.encode(x, True))
    train_df['en'] = train_df['en'].apply(lambda x: en_tokenizer.encode(x, True))

    # 保存训练集
    train_df.to_json(PROCESSED_DATA_DIR / "train.jsonl", orient='records', lines=True)

    # # 构建测试集
    test_df['zh'] = test_df['zh'].apply(lambda x: zh_tokenizer.encode(x, True))
    test_df['en'] = test_df['en'].apply(lambda x: en_tokenizer.encode(x, True))
    # # 保存测试集
    test_df.to_json(PROCESSED_DATA_DIR / "test.jsonl", orient='records', lines=True)

    print('Done.')


if __name__ == '__main__':
    process()