# 导包
from turtledemo.penrose import start

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers import AutoModelForSequenceClassification, AutoModelForMaskedLM, AutoModelForQuestionAnswering
from transformers import AutoModelForSeq2SeqLM, AutoModelForTokenClassification


# todo 1.文本分类
def dm01_text_classification():
    # 1.创建秘书
    my_tokenizer = AutoTokenizer.from_pretrained(r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\chinese_sentiment')
    # 2.创建老板
    my_model = AutoModelForSequenceClassification.from_pretrained(
        r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\chinese_sentiment')
    # 3.秘书转数据
    message = '人生该如何起头'
    msg_tensor1 = my_tokenizer.encode(
        text=message,
        return_tensors='pt',
        padding='max_length',
        truncation=True,
        max_length=5,
    )
    # print(msg_tensor1)
    """
    {
        'input_ids': tensor([[ 101,  782, 4495, 6421, 1963,  862, 6629, 1928,  102]]), 
        'token_type_ids': tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0]]), 
        'attention_mask': tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1]])
    }
    """

    # 4.老板处理数据
    my_model.eval()
    result = my_model(msg_tensor1)
    print(result)


# todo 2.特征提取
def dm02_feature_extraction():
    # 1.创建秘书
    my_tokenizer = AutoTokenizer.from_pretrained(r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\bert-base-chinese')
    # 2.创建老板
    my_model = AutoModel.from_pretrained(
        r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\bert-base-chinese')
    # 3.秘书转数据
    message = ['风骚律师', '人生该如何起头']
    msg_tensor = my_tokenizer(
        text=message,
        return_tensors='pt',
        padding='max_length',
        truncation=True,
        max_length=30,
    )

    # 4.老板处理数据
    my_model.eval()
    result = my_model(**msg_tensor)
    print(f'结果的最后一层隐藏状态：{result.last_hidden_state.shape}')
    print(f'结果的最后一层池化层：{result.pooler_output.shape}')


# todo 3.完形填空
def dm03_fill_mask():
    model_path = r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\chinese-bert-wwm'
    # 1.创建秘书
    my_tokenizer = AutoTokenizer.from_pretrained(model_path)
    # 2.创建老板
    my_model = AutoModelForMaskedLM.from_pretrained(model_path)
    # 3.秘书转数据
    message = '我明天想去[MASK]家吃饭'
    msg_tensor = my_tokenizer(
        text=message,
        return_tensors='pt',
    )

    # 4.老板处理数据
    my_model.eval()
    result = my_model(**msg_tensor)
    print(result)
    print(f'logits的维度:{result.logits.shape}')

    # 5.获取结果并打印
    mask_predict_idx = torch.argmax(result.logits[0][6]).item()
    print(f'MASK位置索引：{mask_predict_idx}')

    print(f'将最高概率的下标转为对应的字符：{my_tokenizer._convert_id_to_token(mask_predict_idx)}')


# todo 4.阅读理解
def dm04_question_answering():
    model_path = r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\chinese_pretrain_mrc_roberta_wwm_ext_large'
    # 1.创建秘书
    my_tokenizer = AutoTokenizer.from_pretrained(model_path)
    # 2.创建老板
    my_model = AutoModelForQuestionAnswering.from_pretrained(model_path)
    # 3.秘书转数据
    context = '我叫汤圆,我是一个小狗,我喜欢吃东西和睡大觉'
    questions = ['你是谁？', '你是什么？', '你的爱好是什么？']
    for question in questions:
        input = my_tokenizer(question, context, return_tensors='pt')
        print(input)
        # 4.老板处理数据
        my_model.eval()
        output = my_model(**input)


        # 5.获取结果并打印
        start, end = torch.argmax(output.start_logits), torch.argmax(output.end_logits) + 1
        print(f'答案开始索引：{start}，答案结束索引：{end}')
        answer = my_tokenizer.convert_ids_to_tokens(input.input_ids[0][start:end])
        print(f'问题是：{question}  答案：{answer}')


if __name__ == '__main__':
    # dm01_text_classification()

    # dm02_feature_extraction()

    # dm03_fill_mask()

    dm04_question_answering()