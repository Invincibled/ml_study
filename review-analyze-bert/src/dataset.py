# 1. 定义Dataset
from datasets import load_from_disk
from torch.utils.data import DataLoader
from config import PROCESSED_DATA_DIR, BATCH_SIZE

# 2 提供一个获取dataloader的方法
def get_dataloader(train=True):
    path = str(PROCESSED_DATA_DIR / "train" if train else PROCESSED_DATA_DIR / "test")
    dataset =load_from_disk(path)
    dataset.set_format(type='torch')
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


if __name__ == '__main__':
    train_dataloader = get_dataloader(train=True)
    test_dataloader = get_dataloader(train=False)
    print(len(train_dataloader))
    print(len(test_dataloader))

    for batch in train_dataloader:
        for key,value in batch.items():
            print(key, value.shape)
        break