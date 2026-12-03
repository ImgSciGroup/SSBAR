from sklearn import metrics
import numpy as np
import cv2

class Evaluation():
    # 计算各应用评价指标
    def __init__(self, label, pred):
        super(Evaluation, self).__init__()
        self.label = label
        self.pred = pred
        self.TP, self.TN, self.FP, self.FN = self.ConfusionMatrix()

    def ConfusionMatrix(self):
        TP = 0
        TN = 0
        FP = 0
        FN = 0
        raw = self.label.shape[0]
        col = self.label.shape[1]
        for i in range(raw):
            for j in range(col):
                if self.label[i, j] == 255 and self.pred[i, j] == 255:
                    TP = TP + 1
                if self.label[i, j] == 0 and self.pred[i, j] == 0:
                    TN = TN + 1
                if self.label[i, j] == 0 and self.pred[i, j] == 255:
                    FP = FP + 1
                if self.label[i, j] == 255 and self.pred[i, j] == 0:
                    FN = FN + 1
        return TP, TN, FP, FN

    # return FA, MA, TE
    def CD_indicators(self):
        # 二分类混淆矩阵解释说明(0为未变化；1为变化)
        #                    0  1(pred)
        # [[a,b]   (label) 0[TP,FP]
        # [c, d]]          1[FN,TN]
        ######################################
        # Report_ConfusionMat = metrics.confusion_matrix(y_true=self.label.flatten(), y_pred=self.pred.flatten())
        # if Report_ConfusionMat.size == 1:
            # return 0.0, 0.0, 0.0
        # else:
        TP = self.TP
        TN = self.TN
        FP = self.FP
        FN = self.FN
        # TP, TN, FP, FN = self.ConfusionMatrix()
        if TP == 0:
            FA = FP / (FP + TN)
            MA = 100.0
            TE = (FP + FN) / (TP + TN + FP + FN)
            return FA*100, MA, TE*100
        else:
            FA = FP / (FP + TN)
            MA = FN / (FN + TP)
            TE = (FP + FN) / (TP + TN + FP + FN)
            return FA*100, MA*100, TE*100

    # return OA, kappa, AA
    def Classification_indicators(self):
        TP = self.TP
        TN = self.TN
        FP = self.FP
        FN = self.FN
        if TP == 0 and FN == 0:
            OA = (TP + TN) / (TP + TN + FP + FN)
            Pe = (TP + FP)*(TP + FN)+(FN + TN)*(FP +TN)
            kappa = (OA-Pe) / (1.0 - Pe)
            AA = (0.0 + TN / (TN + FP)) / 2
            return OA*100, kappa, AA*100
        else:
            OA = (TP + TN) / (TP + TN + FP + FN)
            kappa = metrics.cohen_kappa_score(label.flatten(), pred.flatten())
            AA = (TP / (TP + FN) + TN / (TN + FP)) / 2
            return OA*100, kappa*100, AA*100

    # Completeness, Correctness, Quality
    def Landsilde_indicators(self):
        TP = self.TP
        TN = self.TN
        FP = self.FP
        FN = self.FN
        if TP == 0:
            Completeness = 0.0
            Correctness = 0.0
            Quality = 0.0
            return Completeness, Correctness, Quality
        else:
            Completeness = TP / (TP + FN)
            Correctness = TP / (TP + FP)
            Quality = TP / (TP + FP + FN)
            return Completeness*100, Correctness*100, Quality*100

    # return iou
    def IOU_indicator(self):
        if np.where(self.label == 255)[0].shape[0] != 0 or np.where(self.pred == 255)[0].shape[0] != 0:
            num_and = 0
            num_or = 0
            raw = self.label.shape[0]
            col = self.label.shape[1]
            for i in range(raw):
                for j in range(col):
                    if self.label[i, j] == 255 and self.pred[i, j] == 255:
                        num_and += 1
                    if self.label[i, j] == 255 or self.pred[i, j] == 255:
                        num_or += 1
            iou = num_and / num_or
            return iou*100
        else:
            return 100.0

    # return Precision, Recall, F1
    def ObjectExtract_indicators(self):
        if np.where(self.label == 255)[0].shape[0] == 0 and np.where(self.pred == 255)[0].shape[0] == 0:
            return 100.0, 100.0, 100.0
        if np.where(self.label == 255)[0].shape[0] == 0 or np.where(self.pred == 255)[0].shape[0] == 0:
            return 0.0, 0.0, 0.0
        else:
            labels = [255]
            target_names = ['changed']
            Report_PRF = metrics.classification_report(y_true=self.label.flatten(), y_pred=self.pred.flatten(),
                                                       labels=labels,
                                                       target_names=target_names, output_dict=True)
            Precision = Report_PRF['changed']['precision']
            Recall = Report_PRF['changed']['recall']
            F1 = Report_PRF['changed']['f1-score']
            return Precision*100, Recall*100, F1*100


if __name__ == "__main__":
    pred_path =  "F:\\Proposed-2021316\\DeepLearning\\Learning\\U-Net\\data\\data\\test/0_res.png"
    label_path = "F:\\Proposed-2021316\\DeepLearning\\Learning\\U-Net\\data\\data\\test/0.png"
    pred = cv2.imread(pred_path,0)
    #pred = cv2.cvtColor(pred, cv2.COLOR_BGR2GRAY)
    label = cv2.imread(label_path,0)
    #label = cv2.cvtColor(label, cv2.COLOR_BGR2GRAY)
    Indicators = Evaluation(label, pred)
    OA, kappa, AA = Indicators.Classification_indicators()
    FA, MA, TE = Indicators.CD_indicators()
    CP, CR, AQ = Indicators.Landsilde_indicators()
    IOU = Indicators.IOU_indicator()
    Precision, Recall, F1 = Indicators.ObjectExtract_indicators()
    print("(OA, KC, AA)", OA, kappa, AA)
    print("(FA, MA, TE)", FA, MA, TE)
    print("(CP, CR, AQ)", CP, CR, AQ)
    print("(IoU, Precision, Recall, F1-score)", IOU, Precision, Recall, F1)