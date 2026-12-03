from model.clnet import CLNet
from model.Models import SNUNet_ECAM,Siam_NestedUNet_Conc
from utils.dataset import ISBI_Loader
from model.model.dsamnet import DSAMNet
from torch import optim
import torch.nn as nn
import torch
import torchvision.transforms as Transforms
from tensorboardX import SummaryWriter
import time
import matplotlib.pyplot as plt

def train_net(net, device, data_path, epochs=37 , batch_size=30, lr=0.0001):
    # 加载数据集
    isbi_dataset = ISBI_Loader(data_path,transform=Transforms.ToTensor())
    train_loader = torch.utils.data.DataLoader(dataset=isbi_dataset,
                                             batch_size=batch_size,
                                             shuffle=True)
    #for image1,image2,label in train_loader:
        #print(image1.shape)
    # 定义RMSprop算法
    optimizer = optim.RMSprop(net.parameters(), lr=lr, weight_decay=1e-5, momentum=0.9)
    #optimizer = optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999))
    #optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    # scheduler1 = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 20, 30, 40, 50, 55, 60, 65, 70], gamma=0.9)
    scheduler1 = torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[10, 20, 30, 40, 50, 55, 60, 65, 70, 75, 80, 85, 90],gamma=0.9)
    # 定义loss
    criterion = nn.BCEWithLogitsLoss()
    # best loss, 初始化为正无穷
    best_loss = float('inf')
    epoch_list = []
    loss_list = []
    f_time = open('train_time.txt', 'w')
    f_loss = open('train_loss.txt', 'w')
    # 训练epochs次
    starttime = time.time()
    #writer = SummaryWriter('runs/exp')
    # 训练epochs次
    for epoch in range(epochs):
        # 训练模式
        net.train()
        # 按照batch_size开始训练
        sum_loss = 0
        times = 0
        for image1,image2, label, in train_loader:
            optimizer.zero_grad()
            num=0
            # 将数据拷贝到device中
            image1 = image1.to(device=device, dtype=torch.float32)
            #print(image1.shape)
            image2 = image2.to(device=device, dtype=torch.float32)
            #print(image2.shape)
            label = label.to(device=device, dtype=torch.float32)
            #print(label.shape)
            # 使用网络参数，输出预测结果
            pred,_,_= net(image1,image2)
            print(pred.shape)
            # 计算loss
            loss = criterion(pred, label)
            # writer.add_scalar('epoch', loss, global_step=epoch)
            # writer.add_scalar('train_total_num', loss, global_step=num)
            times += 1
            #print(times)
            sum_loss += float(loss)
            print(epoch)
            print('Loss/train', loss.item())
            print('-----------------------')
            # 保存loss值最小的网络参数
            if loss < best_loss:
                best_loss = loss
                torch.save(net.state_dict(), 'best_model.pth')
            # 更新参数
            loss.backward()
            optimizer.step()
            scheduler1.step()
            num+=1
        #print(sum_loss, times)
        loss_list.append(sum_loss / times)
        epoch_list.append(epoch)
    endtime = time.time()
    print(endtime-starttime)
    for i in range(len(loss_list)):
        f_loss.write(str(loss_list[i])+'\n')
        '''
    plt.title("Model loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.plot(epoch_list, loss_list)

    plt.savefig("loss.png")
    plt.show()
    '''
    f_loss.close()
    # writer.close()

if __name__ == '__main__':
    # 选择设备，有cuda用cuda，没有就用cpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 加载网络，图片单通道1，分类1(目标)
    #device = "cpu"
    #net = SNUNet_ECAM()
    net = DSAMNet()
    # 将网络拷贝到device中
    net.to(device=device)
    # 指定训练集地址，开始训练
    data_path = "./data/JN/train/"
    train_net(net, device, data_path)