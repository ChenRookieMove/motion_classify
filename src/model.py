import torch
import torch.nn as nn
from config import *



## 自定义神经网络类(基于LSTM)
class ReviewAnalysisModel(nn.Module):
    def __init__(self, vocab_size, padding_idx):
        super().__init__()
        # 词嵌入层，指定填充词id
        self.embedding = nn.Embedding(num_embeddings = vocab_size, embedding_dim=EMBEDDING_SIZE, padding_idx = padding_idx)
        # 单层单向LSTM
        self.lstm =nn.LSTM(EMBEDDING_SIZE,HIDDEN_SIZE,batch_first=True)
        # 全连接层，预测输出维度为1（代表属于正向评价的评分）
        self.linear =nn.Linear(HIDDEN_SIZE,out_features=1)

    def forward(self,x):
        embed = self.embedding(x)
        #LSTM 前向传播，得到输出(N，L，hidden_size)
        output,(_,_) = self.lstm(embed)
        #取真实的最后一个隐状态，作为上下文的特征向量
        indices = torch.arange(output.shape[0])
        lengths = (x!= self.embedding.padding_idx).sum(dim=1)  #计算每个序列的真实长度
        ## 重点：用列表索引，来取出真实的最后一个隐状态
        features = output[indices,lengths-1]
        # 全连接层整合特征，得到预测输出，形状(N,1),再降维成一维(N,)（才能和目标值相同，用sigmoid计算损失。）
        result = self.linear(features).squeeze(-1)
        return result



if __name__ == '__main__':
    vocab_size = 1000
    input = torch.randint(vocab_size,size=(64,5))
    print(input)
    model = ReviewAnalysisModel(vocab_size,padding_idx=0 )
    output = model(input)
    print(output.shape)
