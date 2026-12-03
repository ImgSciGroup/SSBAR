function [E]=EnergyOfFeatureField(image,mu,sigma,class_number,potential_b)
% 计算特征场能量
% image - 向量化的数字图像
% mu - 均值矩阵
% sigma - 方差矩阵
% class_number - 图像的分类数

n=size(image,1);
E=zeros(n,class_number);
for i=1:class_number
    mu_i=mu(i,:);
    sigma_i=sigma(:,:,i);
    diff_i=image-repmat(mu_i,[n,1]);
    E(:,i)=sum(diff_i*inv(sigma_i).*diff_i,2)+log(det(sigma_i));
end
%total_E=sum(E,2);
%total_E=repmat(total_E,[1,2]);
%E=E./total_E;
%E=E*potential_b;
E=E./2;
end
