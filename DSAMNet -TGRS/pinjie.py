import glob
import math
import os
import random

import numpy
import numpy as np
import cv2
import cv2 as cv
# img1= cv.imread("data_Img5/pinjie/test_1.png")
# img2 = cv.imread("data_Img5/pinjie/test_2.png")
# img=np.zeros((1000,2000,3),np.uint8)
# img[0:1000,0:1000]=img1[0:1000,0:1000]
# img[0:1000,1000:2000]=img2[0:1000,0:1000]
# cv2.imshow("Sdsad",img)
# cv2.imwrite("data_Img5/pinjie/res.png",img)
# cv2.waitKey(0)

def pinjie(H,W):
    t=1
    img = np.zeros((H, W, 3), np.uint8)
    for i in range(4):
        for j in range(4):
            path='./data/Forest/test/result/Cilp_Image_'+str(t)+'_res.png'
            image=cv2.imread(path)
            img[i*512:(i+1)*512,j*512:(j+1)*512]=image[0:512,0:512]
            t+=1
    path1 = './data/Forest/test/result/TM.png'
    cv2.imwrite(path1,img)
pinjie(2048,2048)
# root_path="data_img7/pred"
# imgs1=glob.glob(os.path.join(root_path, 'result/*.png'))
# print(len(imgs1))
# cv2.imshow("sddsa",img)

