
import torch
from transformers import  BertTokenizer,BertForMaskedLM


# todo 3.完形填空
def dm03_fill_mask():
    model_path = r'D:\develop\pythonDemo\pyDemo06\PretrainedModel\chinese-bert-wwm'
    # 1.创建秘书
    my_tokenizer = BertTokenizer.from_pretrained(model_path)
    # 2.创建老板
    my_model = BertForMaskedLM.from_pretrained(model_path)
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

if __name__=='__main__':
    dm03_fill_mask()