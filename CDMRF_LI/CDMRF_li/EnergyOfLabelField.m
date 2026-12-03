function [E]=EnergyOfLabelField(segmentation,potential_a,width,height,class_number)

%segmentation- 向量化的像素标记矩阵
%potential_a - Potts模型势函数取值
%width, height - 图像大小

n=size(segmentation,1);
segmentation=reshape(segmentation,[width height]);
segmentation=segmentation-1;

Nei8=imstack2vectors(NeiX(segmentation));
E=zeros(n,class_number);
for i=1:class_number
    E(:,i)=sum(Nei8~=i-1,2);
end
%E=E/8;
E=E*potential_a;
end