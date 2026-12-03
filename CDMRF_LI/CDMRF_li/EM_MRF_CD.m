function segmentation=EM_MRF_CD(potential,maxIter,class_number,diff_norm)
%计算混合高斯模型的均值方差

[width,height,bands]=size(diff_norm);

image=imstack2vectors(diff_norm);

[cm_em,T,miu,sigma]=EM_Bayes(diff_norm);
% figure,imshow(cm_em,[]);
% cm_em=FCM_Initial(diff_norm);
% cm_em = Kmeans_Initial(diff_norm);
segmentation=imstack2vectors(cm_em);

% %两种初始化方法
% segmentation=FCM_Initial(diff_norm);
% %segmentation = Kmeans_Initial(diff_norm);
% 
% segmentation = reshape(segmentation, width, height);
% figure,imshow(segmentation,[]);
% segmentation = imstack2vectors(segmentation);

%[cm_em,T,miu,sigma]=EM_Bayes(diff_norm);
% [miu,sigma]=GMM_parameter(image,segmentation,class_number);

% [width,height,bands]=size(image);
% image=imstack2vectors(image);
% segmentation=imstack2vectors(cm_em);
%ICM method to compute change map
iter=0;
[mu,sigma]=GMM_parameter(image,segmentation,class_number);
while(iter<maxIter)
    Ef=EnergyOfFeatureField(image,mu,sigma,class_number);
    E1=EnergyOfLabelField(segmentation,potential,width,height,class_number);
    E=Ef+E1;
    [tm,segmentation]=min(E,[],2);
    iter=iter+1;
end

% %ICM method to compute change map
% iter=0;
% while(iter<maxIter)
%     %估计特征场参数
% %     [miu,sigma]=GMM_parameter(image,segmentation,class_number);
%     %计算特征场能量
%     Ef=EnergyOfFeatureField(image,miu,sigma,class_number,1);
%     %计算标记场能量
%     El=EnergyOfLabelField(segmentation,potential,width,height,class_number);
%     %计算新的分割结果
%     E=Ef+El;
%     [tm,segmentation]=min(E,[],2);
%     %更新迭代条件
%     iter=iter+1;
% end
segmentation=reshape(segmentation,[width height]);
segmentation=segmentation-1;
end