import torch
from config import *
from model import ReviewAnalysisModel
from tokenizer import JiebaTokenizer
# 核心预测逻辑函数，返回一批数据的预测概率
def predict_batch(model,inputs):
    model.eval()
    #前向传播
    with torch.no_grad():
        outputs = model(inputs)  ## 形状（batch_size）
    # 转换为预测概率
    batch_results = torch.sigmoid(outputs)
    return batch_results.tolist()
def predict(text,model,tokenizer,device):
    ids = tokenizer.encode(text,SEQ_LEN)
    input = torch.tensor([ids],dtype=torch.long).to(device)  ###因为定义的model需要接受2维数据
    results = predict_batch(model,input)
    return results[0]  ##只有唯一的一个数据
def run_predict():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = JiebaTokenizer.from_vocab(MODEL_DIR/VOCAB_FILE)
    print('词表加载成功')
    model = ReviewAnalysisModel(vocab_size=tokenizer.vocab_size,padding_idx=tokenizer.pad_id).to(device)
    model.load_state_dict(torch.load(MODEL_DIR/BEST_MODEL))
    print('模型加载成功')
    ## 运行语句
    print('欢迎使用文本情感分析模型！输入q或者quit退出...')
    while True:
        user_input = input('>')
        if user_input.strip() in ['q','quit']:
            print('欢迎下次再来')
            break
        if user_input.strip() =='':
            print('请输入有效内容')
            continue
      ### 根据预测概率，判断是正向还是负向评价
        reslut = predict(user_input,model,tokenizer,device)
        if reslut>0.5:
            print(f'正向评价(置信度:{reslut})')
        else:
            print(f'负向评价(置信度:{1-reslut})')

if __name__ == '__main__':
    # text  = "我们公司"
    # top5_tokens = predict(text)
    # print(top5_tokens)
    run_predict()