import torch
from tqdm import tqdm
from config import *
from model import ReviewAnalysisModel
from dataset import get_dataloader
from predict import predict_batch    # 预测核心逻辑，得到批数据预测概率
from tokenizer import JiebaTokenizer



def evaluate(model,dataloader,device):
    correct_count = 0
    total_count =0

    with torch.no_grad():
        for inputs,targets in tqdm(dataloader, desc='评估：'):
            inputs,targets = inputs.to(device),targets.to(device)
            # 前向传播，得到预测概率
            batch_resluts = predict_batch(model,inputs)
            # 做拉链，对比每条数据的预测概率和目标分类
            # 1. 为什么代码里要用它？
            # 在这段深度学习评估代码中，你面临的情况是：
            # targets: 是这一批次（Batch）的真实标签集合，例如：[0, 1, 1, 0]
            # batch_results: 是模型对这一批次预测出的概率集合，例如：[0.1, 0.8, 0.7, 0.3]
            # 如果你直接循环其中一个，很难同时拿到对应的另一个。通过 zip(targets, batch_results)，程序会把它们打包成一个个配对的小元组：
            # (0, 0.1) -> 第一条数据的真实标签和预测值
            # (1, 0.8) -> 第二条数据的真实标签和预测值
            # ...以此类推#
            for target,result in zip(targets,batch_resluts):
                total_count +=1
                #判断越策概率是否大于0.5
                result=1  if result>0.5 else 0
                if result == target:
                    correct_count +=1

    return correct_count/total_count

def run_evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = JiebaTokenizer.from_vocab(MODEL_DIR/VOCAB_FILE)
    print('词表加载成功')
    model = ReviewAnalysisModel(vocab_size=tokenizer.vocab_size,padding_idx=tokenizer.pad_id).to(device)
    model.load_state_dict(torch.load(MODEL_DIR/BEST_MODEL))
    print('模型加载成功')
    test_dataloader =get_dataloader(train=False)
    for inputs, targets in test_dataloader:
        print("max input:", inputs.max().item())
        print("vocab_size:", tokenizer.vocab_size)
        break
    acc = evaluate(model,test_dataloader,device)
    print('评估结果：')
    print('准确率:',acc)
if __name__ == '__main__':
    run_evaluate()