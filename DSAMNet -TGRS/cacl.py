import cv2
import math
def std(x,y,winsize):
    img = cv2.imread(R"D:\\Img99.tif")
    x_min = x-int(winsize/2)
    x_max = x+int(winsize/2)
    y_min = y - int(winsize / 2)
    y_max = y + int(winsize / 2)
    sum =0
    for i in range (x_min,x_max):
        for j in range (y_min,y_max):
            sum += img[i][j][0]

    avg = float(sum/(winsize**2))
    print(avg)
    res = 0
    for i in range (x_min,x_max):
        for j in range (y_min,y_max):
            res += ((img[i][j][0]-avg)**2)
    return math.sqrt(res/(winsize**2))

def clipimage():
    img1 = cv2.imread("./C/CDMRF.png")
    img2 = cv2.imread("./C/DSAMnet/DSAMnet.png")
    for i in range(img2.shape[0]):
        for j in range(img2.shape[1]):
            img2[i][j] = 0
    for i in range(580,img2.shape[0]):
        for j in range(350,img2.shape[1]):
            img2[i][j] = img1[i][j]
    cv2.imwrite("CDMRF2.png",img2)

clipimage()

