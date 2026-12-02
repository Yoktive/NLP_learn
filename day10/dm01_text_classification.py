

import fasttext

# todo 1.直接训练
def dm01_basic():
    # 1.获取训练模型，有监督学习
    model=fasttext.train_supervised('./data/cooking_train.txt')

    # 2.使用模型进行预测
    result1=model.predict('If salt dehydrates the meat, then why would brining make it more juicy as a whole?')
    print(f'result1的预测结果为：{result1}')

    result2=model.predict('Where can I buy rose petals that are safe for human consumption?')
    print(f'result2的预测结果为：{result2}')

    result3 = model.predict('Using Sourdough Breads to reduce Fructans')
    print(f'result3的预测结果为：{result3}')

    result5= model.test('./data/cooking_valid.txt')
    print(f'模型在测试集上的测试结果为：{result5}')

# todo 2.对数据做预处理（统一小写，符号前加空格）
def dm02_data_preprcess():
    # 1.获取训练模型，有监督学习
    model=fasttext.train_supervised('./data/cooking.pre.train')

    # 2.使用模型进行预测
    result1=model.predict('if salt dehydrates the meat, then why would brining make it more juicy as a whole ?')
    print(f'result1的预测结果为：{result1}')

    result2=model.predict('where can i buy rose petals that are safe for human consumption ?')
    print(f'result2的预测结果为：{result2}')

    result3 = model.predict('using sourdough breads to reduce fructans')
    print(f'result3的预测结果为：{result3}')

    result5= model.test('./data/cooking.pre.valid')
    print(f'模型在测试集上的测试结果为：{result5}')

# todo 3.在上面基础上多增加训练轮数（默认5轮）
def dm03_epoch():
    # 1.获取训练模型，有监督学习
    model=fasttext.train_supervised('./data/cooking.pre.train',epoch=30)

    # 2.使用模型进行预测
    result1=model.predict('if salt dehydrates the meat, then why would brining make it more juicy as a whole ?')
    print(f'result1的预测结果为：{result1}')

    result2=model.predict('where can i buy rose petals that are safe for human consumption ?')
    print(f'result2的预测结果为：{result2}')

    result3 = model.predict('using sourdough breads to reduce fructans')
    print(f'result3的预测结果为：{result3}')

    result5= model.test('./data/cooking.pre.valid')
    print(f'模型在测试集上的测试结果为：{result5}')

# todo 4.在上面基础上调整学习率
def dm04_lr():
    # 1.获取训练模型，有监督学习
    model=fasttext.train_supervised('./data/cooking.pre.train',epoch=30,lr=1)

    # 2.使用模型进行预测
    result1=model.predict('if salt dehydrates the meat, then why would brining make it more juicy as a whole ?')
    print(f'result1的预测结果为：{result1}')

    result2=model.predict('where can i buy rose petals that are safe for human consumption ?')
    print(f'result2的预测结果为：{result2}')

    result3 = model.predict('using sourdough breads to reduce fructans')
    print(f'result3的预测结果为：{result3}')

    result5= model.test('./data/cooking.pre.valid')
    print(f'模型在测试集上的测试结果为：{result5}')

# todo 5.在上面基础上增加Ngram
def dm05_ngram():
    # 1.获取训练模型，有监督学习
    model=fasttext.train_supervised('./data/cooking.pre.train',epoch=30,lr=1,wordNgrams=2)

    # 2.使用模型进行预测
    result1=model.predict('if salt dehydrates the meat, then why would brining make it more juicy as a whole ?')
    print(f'result1的预测结果为：{result1}')

    result2=model.predict('where can i buy rose petals that are safe for human consumption ?')
    print(f'result2的预测结果为：{result2}')

    result3 = model.predict('using sourdough breads to reduce fructans')
    print(f'result3的预测结果为：{result3}')

    result5= model.test('./data/cooking.pre.valid')
    print(f'模型在测试集上的测试结果为：{result5}')

# todo 6.在上面基础上调整损失函数（Softmax改为hs层次Softmax）
def dm06_loss():
    # 1.获取训练模型，有监督学习
    model=fasttext.train_supervised('./data/cooking.pre.train',epoch=30,lr=1,wordNgrams=2,loss='hs')

    # 2.使用模型进行预测
    result1=model.predict('if salt dehydrates the meat, then why would brining make it more juicy as a whole ?')
    print(f'result1的预测结果为：{result1}')

    result2=model.predict('where can i buy rose petals that are safe for human consumption ?')
    print(f'result2的预测结果为：{result2}')

    result3 = model.predict('using sourdough breads to reduce fructans')
    print(f'result3的预测结果为：{result3}')

    result5= model.test('./data/cooking.pre.valid')
    print(f'模型在测试集上的测试结果为：{result5}')

# todo 7.从上面基础上将手动调参变为自动调参
def dm07_auto():
    # 1.获取训练模型，有监督学习
    model=fasttext.train_supervised(
        input='./data/cooking.pre.train',
        autotuneValidationFile='./data/cooking.pre.valid',
        autotuneDuration=180
                             )

    # 2.使用模型进行预测
    result1=model.predict('if salt dehydrates the meat, then why would brining make it more juicy as a whole ?')
    print(f'result1的预测结果为：{result1}')

    result2=model.predict('where can i buy rose petals that are safe for human consumption ?')
    print(f'result2的预测结果为：{result2}')

    result3 = model.predict('using sourdough breads to reduce fructans')
    print(f'result3的预测结果为：{result3}')

    result5= model.test('./data/cooking.pre.valid')
    print(f'模型在测试集上的测试结果为：{result5}')

# todo 8.从上面基础上加入处理多分类多标签的问题
def dm08_multi_label():
    # 1.获取训练模型，有监督学习
    model=fasttext.train_supervised(
        input='./data/cooking.pre.train',
        epoch=25,
        lr=0.2,
        wordNgrams=2,
        loss='ova'
                             )

    # 2.使用模型进行预测
    result1=model.predict('if salt dehydrates the meat, then why would brining make it more juicy as a whole ?',k=3,threshold=0.5)
    print(f'result1的预测结果为：{result1}')

    result2=model.predict('where can i buy rose petals that are safe for human consumption ?',k=-1)
    print(f'result2的预测结果为：{result2}')

    result3 = model.predict('using sourdough breads to reduce fructans')
    print(f'result3的预测结果为：{result3}')

    result5= model.test('./data/cooking.pre.valid')
    print(f'模型在测试集上的测试结果为：{result5}')

# todo 9.模型的保存与加载
def dm09_save():
    model=fasttext.train_supervised('./data/cooking.pre.train',epoch=30,lr=1,wordNgrams=2)

    model.save_model('./model/fasttext_model.medol')

    model2=fasttext.load_model('./model/fasttext_model.medol')

    result3 = model2.predict('using sourdough breads to reduce fructans')
    print(f'result3的预测结果为：{result3}')




if __name__=='__main__':
    # dm01_basic() #模型在测试集上的测试结果为：(3000, 0.128, 0.055355340925472105)

    # dm02_data_preprcess() #模型在测试集上的测试结果为：(3000, 0.18033333333333335, 0.07798760271010523)

    # dm03_epoch() #模型在测试集上的测试结果为：(3000, 0.5443333333333333, 0.23540435346691654)

    # dm04_lr() #模型在测试集上的测试结果为：(3000, 0.5943333333333334, 0.25702753351592905)

    # dm05_ngram() #模型在测试集上的测试结果为：(3000, 0.616, 0.26639757820383453)

    # dm06_loss() #模型在测试集上的测试结果为：(3000, 0.5926666666666667, 0.25630676084762866)

    # dm07_auto() #模型在测试集上的测试结果为：(3000, 0.5453333333333333, 0.23583681706789678)

    # dm08_multi_label() #模型在测试集上的测试结果为：(3000, 0.6036666666666667, 0.2610638604584114)

    dm09_save() #result3的预测结果为：(('__label__sourdough',), array([0.64811218]))