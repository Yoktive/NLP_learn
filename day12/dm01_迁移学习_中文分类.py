"""
案例：
    NLP任务 → 中文分类案例。
任务介绍：
    直接加载预训练模型进行输入文本的特征表示，后接自定义网络进行微调输出结果。
数据介绍：
    数据文件有3个，分别是：train.csv, test.csv, validation.csv 三个文件的数据格式都是一样的。
        label                text
        标签(1:好评,0:差评)    文本
"""

# 导包
import torch
import torch.nn as nn
from torch import optim, no_grad
from torch.utils.data import DataLoader
from datasets import load_dataset
import time

from torchgen.api.cpp import return_type
from tqdm import tqdm
from transformers import BertTokenizer, BertModel
# from transformers import AdamW
from rich import print

# 使用GPU或者MPS(苹果的M系列芯片)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# todo 1.加载分类器
my_tokenizer = BertTokenizer.from_pretrained(r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\bert-base-chinese')
# todo 2.加载模型
my_pre_model = BertModel.from_pretrained(r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\bert-base-chinese').to(device)


# todo 3.加载数据集
def dm_file2datase():
    # ------------------------------- 加载训练集 ---------------------------------
    train_dataset = load_dataset(path='csv', data_files=r'./data/train.csv', split='train')
    print(f'train_datast里面的数据：{train_dataset}')
    print(f'train_datast的长度：{len(train_dataset)}')
    print(f'前三条数据：{train_dataset[0:3]}')
    # ------------------------------- 加载测试集 ---------------------------------
    test_dataset = load_dataset(path='csv', data_files=r'./data/test.csv', split='train')
    print(f'test_dataset里面的数据：{test_dataset}')
    print(f'test_dataset的长度：{len(test_dataset)}')
    print(f'前三条数据：{test_dataset[0:3]}')
    # ------------------------------- 加载验证集 ---------------------------------
    valid_dataset = load_dataset(path='csv', data_files=r'./data/validation.csv', split='train')
    print(f'valid_dataset里面的数据：{valid_dataset}')
    print(f'valid_dataset的长度：{len(valid_dataset)}')
    print(f'前三条数据：{valid_dataset[0:3]}')
    # 返回加载好了的数据
    return train_dataset, test_dataset, valid_dataset


# todo 4.数据整理函数，处理批次数据，统一格式并转换为：模型输入
def collate_fn1(data):
    # 1.提取文本和标签
    sens = [item['text'] for item in data]
    labels = [item['label'] for item in data]

    # 2.批量将文本转为模型需要的输入格式
    inputs = my_tokenizer(
        sens,
        truncation=True,
        max_length=300,
        padding='max_length',
        return_tensors='pt',
        return_length=True
    )

    # 3.整理文本转换后的数据
    # print(f'input里面的真实数据为：{inputs}')
    # input里面三个主要数据
    input_ids = inputs['input_ids']
    token_type_ids = inputs['token_type_ids']
    attention_mask = inputs['attention_mask']

    # 4.标签也转为张量
    labels = torch.LongTensor(labels)

    # 5.返回结果
    return input_ids, token_type_ids, attention_mask, labels


# todo 5.获取数据加载器
def get_dataloader():
    # 1.加载训练集数据
    train_dataset = load_dataset(path='csv', data_files=r'./data/train.csv', split='train')
    # 2.将上述数据集对象封装为数据加载器
    my_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=8,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_fn1,
    )
    # 3.返回数据加载器
    return my_dataloader


# todo 6.定义下游模型
class AiModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 定义全连接层，让bert模型的786维->2维
        self.linear = nn.Linear(768, 2)

    # 前向传播
    def forward(self, input_ids, token_type_ids, attention_mask):
        # 1.不计算BERT预训练模型的梯度，避免训练预训练的模型参数，仅训练自定义模型的参数

        # 2.获取BERT模型的输出
        bert_output = my_pre_model(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
        )
        # 3.进行分类
        output = self.linear(bert_output.pooler_output)
        # 4.返回处理后的结果
        return output


# todo 7.测试模型
def use_Aimodel():
    # 1.获取数据加载器
    my_dataloader = get_dataloader()
    # 2.实例化模型
    my_model = AiModel().to(device)

    for input_ids, token_type_ids, attention_mask, labels in my_dataloader:
        # 将上述数据移动到GPU
        input_ids = input_ids.to(device),
        token_type_ids = token_type_ids.to(device),
        attention_mask = attention_mask.to(device),
        labels = labels.to(device)

        # 前向传播
        output = my_model(input_ids, token_type_ids, attention_mask)
        print(f'前向传播结果output：{output}')
        break


# todo 8.模型训练
def train_model():
    # 1.加载训练集
    train_dataset = load_dataset(path='csv', data_files=r'./data/train.csv', split='train')
    # 2.创建模型，移动到指定设备上
    my_model = AiModel().to(device)
    # 3.冻结BERT预训练模型的参数
    for param in my_pre_model.parameters():
        param.requires_grad_ = False
    # 4.创建损失函数对象
    criterion = nn.CrossEntropyLoss(reduction='mean')
    # 5.创建优化器对象
    optimizer = optim.Adam(my_model.parameters(), lr=1e-3)
    # 6.设置为训练模式
    my_model.train()
    # 7.开始具体的训练过程（先设置为3轮）
    for epoch_idx in range(3):
        # 7.1 获取本轮训练的开始时间
        start_time = time.time()
        # 7.2 获取数据加载器
        my_dataloader = get_dataloader()
        # 7.3 开始每轮的训练
        for i, (input_ids, token_type_ids, attention_mask, labels) in enumerate(tqdm(my_dataloader), start=1):
            # 参数移动到指定GPU
            input_ids = input_ids.to(device)
            token_type_ids = token_type_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            # 开始前向传播
            output = my_model(input_ids, token_type_ids, attention_mask)
            # 计算损失
            loss = criterion(output, labels)
            # 反向传播,梯度清零,权重更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # 每20轮打印
            if i % 20 == 0:
                # 获取预测结果
                tem = torch.argmax(output, dim=-1)
                # 计算准确率
                acc = (tem == labels).sum().item() / len(labels)
                # 计算使用时间
                use_time = time.time() - start_time
                # 打印信息
                print(
                    f'轮数：{epoch_idx + 1}，迭代步数：{i}，当前损失值：{loss:.2f},ACC准确率：{acc:.2f},耗时：{use_time:.2f}s')

        # 7.4 保存每轮训练的参数权重
        torch.save(my_model.state_dict(), f'./model/classification_{epoch_idx + 1}.bin')


# todo 9.模型评估
def evaluate_model():
    # 1.加载数据集
    test_dataset = load_dataset(path='csv', data_files=r'./data/test.csv', split='train')
    # 2.创建数据加载器对象
    my_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=8,
        shuffle=False,
        drop_last=True,
        collate_fn=collate_fn1,
    )
    # 3.加载训练好的模型
    path = './model/classification_3.bin'
    my_model = AiModel().to(device)
    my_model.load_state_dict(torch.load(path))
    # 4.初始化评估参数
    correct, total = 0, 0
    # 5.设置评估模式
    my_model.eval()
    # 6.迭代预测
    for i, (input_ids, token_type_ids, attention_mask, labels) in enumerate(tqdm(my_dataloader), start=1):
        # 参数移动到指定GPU
        input_ids = input_ids.to(device)
        token_type_ids = token_type_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        # 不计算梯度
        with torch.no_grad():
            # 6.3 前向传播
            output = my_model(input_ids, token_type_ids, attention_mask)
            # 6.4 获取预测结果
            temp = torch.argmax(output, dim=-1)
            # 6.5 统计预测正确的样本数
            correct += (temp == labels).sum().item()
            # 6.6 统计总样本数
            total += len(labels)
            # 6.7 根据进度预测
            if i % 20 == 0:
                print(f'Acc(准确率)：{correct / total:.2f}')
                # 打印每批次第一个样本情况
                text_list = my_tokenizer.decode(input_ids[0], skip_special_tokens=True,
                                                clean_up_tokenization_spaces=True)
                print(f'原始文本是：{text_list}')
                print(f'预测标签是：{temp[0]}，真实标签是：{labels[0]}')


# todo n。测试
if __name__ == '__main__':
    dm_file2datase()

    # train_dataloader = get_dataloader()
    # for batch in train_dataloader:
    #     print(batch)
    #     break

    # use_Aimodel()

    # train_model()

    # evaluate_model()