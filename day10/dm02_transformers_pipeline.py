# 导包
from transformers import pipeline
import torch
import numpy as np


# todo 1.情感分类任务
def dm01_test_classification():
    my_model = pipeline(task='sentiment-analysis',
                        model=r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\chinese_sentiment')

    output = my_model('我爱北京天安门，天安门上太阳升')

    print(f'output:{output}')


# todo 2.特征提取
def dm02_test_feature_extraction():
    my_model = pipeline(task='feature-extraction',
                        model=r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\bert-base-chinese')

    output = my_model('人生该如何起头')

    print(f'output:{output}')
    print(f'output的类型:{type(output)}')
    print(f'output的维度:{np.array(output).shape}')


# todo 3.完形填空
def dm03_test_fill_mask():
    my_model = pipeline(task='fill-mask',
                        model=r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\chinese-bert-wwm')

    output = my_model('我[MASK]你')

    print(f'output:{output}')


# todo 4.阅读理解(版本已经淘汰了问答？)
def dm04_test_question_answering():
    my_model = pipeline(task='question-answering',
                        model=r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\chinese_pretrain_mrc_roberta_wwm_ext_large')

    context = '我叫汤圆，我是一个小狗，我喜欢吃东西和睡大觉'
    questions = ['我叫什么？', '我是什么物种', '我的爱好是什么']

    output = my_model(question=questions, context=context)

    print(f'output的结果为：{output}')


# todo 5.文本摘要
def dm05_test_summarization():
    pipe = pipeline("text-generation", model=r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\distilbart-cnn-12-6')

    text = """BERT is a transformers model pretrained on a large corpus of English data
    in a self-supervised fashion. This means it was pretrained on the raw texts
    only, with no humans labelling them in any way (which is why it can use lots
    of publicly available data) with an automatic process to generate inputs and
    labels from those texts. More precisely, it was pretrained with two objectives:Masked
    language modeling (MLM): taking a sentence, the model randomly masks 15% of the
    words in the input then run the entire masked sentence through the model and has
    to predict the masked words. This is different from traditional recurrent neural
    networks (RNNs) that usually see the words one after the other, or from autoregressive
    models like GPT which internally mask the future tokens. It allows the model to learn
    a bidirectional representation of the sentence.Next sentence prediction (NSP): the models
    concatenates two masked sentences as inputs during pretraining. Sometimes they correspond to
    sentences that were next to each other in the original text, sometimes not. The model then
    has to predict if the two sentences were following each other or not."""

    prompt = f"Summarize the following text:\n{text}"
    output = pipe(text_inputs=prompt, max_new_tokens=100)
    print(output)


# todo 6.阅读理解(版本已经淘汰了问答？)
def dm06_test_ner():
    my_model = pipeline(task='ner',
                        model=r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\roberta-base-finetuned-cluener2020-chinese')

    output = my_model('我爱北京天安门，天安门上太阳升')

    print(f'output的结果为：{output}')

    """
    [
        {'entity': 'B-address', 'score': np.float32(0.8838123), 'index': 3, 'word': '北', 'start': 2, 'end': 3}, 
        {'entity': 'I-address', 'score': np.float32(0.83543724), 'index': 4, 'word': '京', 'start': 3, 'end': 4},
        {'entity': 'I-address', 'score': np.float32(0.42405868), 'index': 5, 'word': '天', 'start': 4, 'end': 5},
        {'entity': 'I-address', 'score': np.float32(0.7524442), 'index': 6, 'word': '安', 'start': 5, 'end': 6}, 
        {'entity': 'I-address', 'score': np.float32(0.6949865), 'index': 7, 'word': '门', 'start': 6, 'end': 7}, 
        
        {'entity': 'B-address', 'score': np.float32(0.65552235), 'index': 9, 'word': '天', 'start': 8, 'end': 9}, 
        {'entity': 'I-address', 'score': np.float32(0.5376772), 'index': 10, 'word': '安', 'start': 9, 'end': 10}, 
        {'entity': 'I-address', 'score': np.float32(0.5108136), 'index': 11, 'word': '门', 'start': 10, 'end': 11}]

    """


if __name__ == '__main__':
    # dm01_test_classification() #output:[{'label': 'star 5', 'score': 0.6490801572799683}]

    # dm02_test_feature_extraction() #output的类型:<class 'list'>  output的维度:(1, 9, 768)

    # dm03_test_fill_mask() # output:[{'score': 0.4332520365715027, 'token': 2695, 'token_str': '愛', 'sequence': '我 愛 你'}, {'score': 0.19461622834205627, 'token': 3221, 'token_str': '是', 'sequence': '我 是 你'}, {'score': 0.0678388848900795, 'token': 4263, 'token_str': '爱', 'sequence': '我 爱 你'}, {'score': 0.029519295319914818, 'token': 1469, 'token_str': '和', 'sequence': '我 和 你'}, {'score': 0.026995278894901276, 'token': 5645, 'token_str': '與', 'sequence': '我 與 你'}]

    # dm04_test_question_answering()

    # dm05_test_summarization()

    dm06_test_ner()
