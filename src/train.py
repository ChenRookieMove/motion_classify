import time
import torch
from torch import nn,optim
from tqdm import tqdm
from config import *
from dataset import get_dataloader
from model import ReviewAnalysisModel
from torch.utils.tensorboard import SummaryWriter
from tokenizer import JiebaTokenizer

def train_one_epoch(model,train_loader,loss,optimizer,device):
    model.train()

    total_loss = 0


    for input,target in tqdm(train_loader,desc='训练：'):
        input,target = input.to(device),target.to(device)
        output = model(input)
        loss_value =loss(output,target)
        loss_value.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss+=loss_value.item()
    return total_loss/len(train_loader)
def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader = get_dataloader()
    tokenizer = JiebaTokenizer.from_vocab(MODEL_DIR/VOCAB_FILE)

    model = ReviewAnalysisModel(vocab_size=tokenizer.vocab_size,padding_idx=tokenizer.pad_id).to(device)
    loss = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(),lr=LEARNING_RATE)
    writer = SummaryWriter(log_dir = LOG_DIR / time.strftime('%Y-%m-%d-%H%M-%S'))

    min_loss = float('inf')
    for epoch in range(EPOCHS):
        print('='*10,f'epoch:{epoch+1}','='*10)
        this_loss = train_one_epoch(model,train_loader,loss,optimizer,device)
        print('本轮训练损失：',this_loss)
        writer.add_scalar('loss',this_loss,epoch+1)

        if this_loss<min_loss:
            min_loss = this_loss
            torch.save(model.state_dict(),MODEL_DIR/BEST_MODEL)
            print('模型保存成功')
    writer.close()
if __name__ == '__main__':
    train()