import pandas as pd
from datasets import load_dataset, ClassLabel
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from config import RAW_DATA_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from tokenizer import JiebaTokenizer


def process():
    print('Processing...')

    dataset = load_dataset("csv", data_files=str(RAW_DATA_DIR / 'online_shopping_10_cats.csv'))['train']

    dataset =  dataset.remove_columns(['cat'])

    dataset = dataset.filter(lambda  x : x['review'] is not None)
    dataset = dataset.cast_column('label', ClassLabel(names=['negative','positive']))
    print(dataset.features)
    dataset_dict = dataset.train_test_split(test_size=0.2, stratify_by_column='label')

    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-chinese")

    def batch_encode(examples):
        inputs = tokenizer(examples['review'], padding='max_length', truncation=True, max_length=128)
        inputs['labels'] = examples['label']
        return inputs

    dataset_dict = dataset_dict.map(batch_encode, batched=True, remove_columns=['review','label'])

    dataset_dict.save_to_disk(PROCESSED_DATA_DIR)


    # df = pd.read_csv(RAW_DATA_DIR / 'online_shopping_10_cats.csv',usecols=[ 'label', 'review'], encoding='utf-8').dropna().sample(frac=0.1)
    # print(df.head())
    # #分层划分训练集和测试集
    # train_df, test_df =  train_test_split(df, test_size=0.2, stratify=df['label'])
    # # 构建词表
    # JiebaTokenizer.build_vocab(train_df['review'].tolist(), MODELS_DIR / "vocab.txt")
    #
    # tokenizer = JiebaTokenizer.from_vocab(MODELS_DIR / "vocab.txt")
    #
    # # 计算序列长度
    # print(train_df['review'].apply(lambda x: len(tokenizer.tokenize(x))).quantile(0.95))
    # # 构建训练集
    # train_df['review'] = train_df['review'].apply(lambda x: tokenizer.encode(x))
    # # 保存训练集
    # train_df.to_json(PROCESSED_DATA_DIR / "train.jsonl", orient='records', lines=True)
    #
    #
    # # 构建测试集
    # test_df['review'] = test_df['review'].apply(lambda x: tokenizer.encode(x))
    # # 保存测试集
    # test_df.to_json(PROCESSED_DATA_DIR / "test.jsonl", orient='records', lines=True)

    print('Done.')


if __name__ == '__main__':
    process()