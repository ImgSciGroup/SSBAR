import glob
import math
import os
import random


import cv2
import cv2 as cv
import numpy as np
def splite(root_path,times):
  for i in range(times):
    imgs1 = glob.glob(os.path.join(root_path, 'image1/*.bmp'))
    length = len(imgs1)
    x= np.random.randint(length)
    image1 = imgs1[x]
    imgs1_1 = image1.replace('train', 'test')
    image1=cv2.imread(image1)
    cv2.imwrite(imgs1_1,image1)
    os.remove(imgs1[x])

    imgs2 = glob.glob(os.path.join(root_path, 'image2/*.bmp'))
    image2 = imgs2[x]
    imgs2_1 = image2.replace('train', 'test')
    image2 = cv2.imread(image2)
    cv2.imwrite(imgs2_1, image2)
    os.remove(imgs2[x])

    label = glob.glob(os.path.join(root_path, 'label/*.bmp'))
    label1 = label[x]
    label1_1 = label1.replace('train', 'test')
    label1 = cv2.imread(label1)
    cv2.imwrite(label1_1, label1)
    os.remove(label[x])

    guide = glob.glob(os.path.join(root_path, 'guide/*.bmp'))
    guide1 = guide[x]
    guide1_1 = guide1.replace('train', 'test')
    guide1 = cv2.imread(guide1)
    cv2.imwrite(guide1_1, guide1)
    os.remove(guide[x])

def crop_bbox(img1,img2,label,Crop_N, L):
    # get shape
    H, W, C= img1.shape

    i=0
    # each crop
    for i in range(Crop_N):
        i=i+1
        # get left top x of crop bounding box
        x1 = np.random.randint(W - L)
        print(x1)
        # get left top y of crop bounding box
        y1 = np.random.randint(H - L)
        # get right bottom x of crop bounding box
        x2 = x1 + L
        # get right bottom y of crop bounding box
        y2 = y1 + L
        img3=img1[y1:y2,x1:x2]
        img4 = img2[y1:y2, x1:x2]
        label1 = label[y1:y2, x1:x2]
        #guilde1 = guide[y1:y2, x1:x2]
        cv.imwrite("./data/JN/train/image1/img_"+str(i)+".bmp", img3)
        cv.imwrite("./data/JN/train/image2/img_"+str(i)+".bmp", img4)
        cv.imwrite("./data/JN/train/label/img_"+str(i)+".bmp", label1)
        #cv.imwrite("data/train/guide/img_" + str(i) + ".png", guilde1)
img1= cv.imread("F:/Proposed-2021316/Chang Detection data/JN/072geotifCut.tif")
img2 = cv.imread("F:/Proposed-2021316/Chang Detection data/JN/09geotifCut.tif")
label = cv.imread("F:/Proposed-2021316/Chang Detection data/JN/JN1-GT.tif")
#guide = cv.imread("Image/Italy.tif")
crop_bbox(img1,img2,label,240,64)

#root_path="./data/JN/train"
#imgs1=glob.glob(os.path.join(root_path, 'image1/*.bmp'))
#times=math.floor(len(imgs1)*0.2)
#

#splite(root_path,times)
# print("okok")
