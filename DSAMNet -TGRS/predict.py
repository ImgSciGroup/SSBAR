import glob
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from model.model.dsamnet import DSAMNet
from model.clnet import CLNet
from model.Models import SNUNet_ECAM,Siam_NestedUNet_Conc
from utils.Evaluation import Evaluation
import torchvision.transforms as Transforms
if __name__ == "__main__":
    # 选择设备，有cuda用cuda，没有就用cpu
    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = 'cpu'
    # 加载网络，图片3通道，分类为1。
    #net = SNUNet_ECAM()
    net = DSAMNet()
    # 将网络拷贝到device
    net.to(device=device)
    # 加载模型参数
    net.load_state_dict(torch.load('best_model.pth', map_location=device))
    # 测试模式
    net.eval()
    trans = Transforms.Compose([Transforms.ToTensor()])
    # 读取所有图片路径
    tests_path = glob.glob('./data/JN/test/image1/*.tif')
    tests_path2 = glob.glob('./data/JN/test/image2/*.tif')
    label_path = glob.glob('./data/JN/test/label/*.tif')
    # 遍历所有图片
    num = 1
    for tests_path,tests_path2,label_path in zip(tests_path,tests_path2,label_path):
        # 保存结果地址
        #save_res_path = '.' + tests_path.split('.')[1] + '_res.png'
        save_res_path = './data/JN/test/JN.png'
        # 读取图片
        test_img = cv2.imread(tests_path)
        test_img2 = cv2.imread(tests_path2)
        label_img = cv2.imread(label_path)
        # 转为灰度图
        test_img = trans(test_img)
        test_img2 = trans(test_img2)
        label_img = trans(label_img)


        test_img = test_img.unsqueeze(0)
        test_img2 = test_img2.unsqueeze(0)
        label_img = label_img.unsqueeze(0)
        #test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
        #label_img = cv2.cvtColor(label_img, cv2.COLOR_BGR2GRAY)
        # label_img = cv2.cvtColor(label_img, cv2.COLOR_BGR2GRAY)
        # 转为batch为1，通道为1，大小为512*512的数组
        test_img = test_img.to(device=device, dtype=torch.float32)
        test_img2 = test_img2.to(device=device, dtype=torch.float32)
        label_img = label_img.to(device=device, dtype=torch.float32)
        #test_img = test_img.reshape(1, 1, test_img.shape[0], test_img.shape[1])
        # 转为tensor
        #img_tensor = torch.from_numpy(test_img)
        # img = img_tensor.to(device=device, dtype=torch.float32)
        #img_tensor = img_tensor.to(dtype=torch.float32)
        # 将tensor拷贝到device中：有gpu就拷贝到gpu，否则就拷贝到cpu
        # 预测
        pred,_,_ = net(test_img,test_img2)
        #pred = F.sigmoid(pred)
        # 提取结果
        pred = np.array(pred.data.cpu()[0])[0]
        # 处理结果
        pred[pred>=0.5] = 255
        pred[pred<0.5] = 0
        #print(num, tests_path)
        # 保存图片
        cv2.imwrite(save_res_path, pred)

