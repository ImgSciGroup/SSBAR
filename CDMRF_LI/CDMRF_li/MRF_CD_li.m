function[segmentation]= MRF_CD_li(diff_norm)

tic;

%% EM-Bayes估计参数和阈值，得到初始变化结果cm_em
% [cm_em,T,miu,sigma]=EM_Bayes(diff_norm);
% cm_em=cm_em+1;%用于MRF过程
[ cm_em ] = landslide_li_MRF( diff_norm );
% se= strel('disk',2);
% fe=imerode(cm_em,se);
% cm_em=imreconstruct(fe,cm_em);
cm_em=cm_em+1;

%% Using MRF to optimize change map

%define parameters
class_number=2;
potential_a=6;
maxIter=50;
image=diff_norm;
clear diff_norm;
[width,height,bands]=size(image);
image=imstack2vectors(image);
segmentation=imstack2vectors(cm_em);
%ICM method to compute change map
iter=0;
[mu,sigma]=GMM_parameter(image,segmentation,class_number);
while(iter<maxIter)
%     [mu,sigma]=GMM_parameter(image,segmentation,class_number);
    Ef=EnergyOfFeatureField(image,mu,sigma,class_number,1);
    E1=EnergyOfLabelField(segmentation,potential_a,width,height,class_number);
    E=Ef+E1;
    [tm,segmentation]=min(E,[],2);
    iter=iter+1;
end
% 
segmentation=reshape(segmentation,[width height]);
segmentation=segmentation-1;
figure;imshow(segmentation);
%  imwrite(segmentation==1,'D:\A.tif');
% figure;imshow(refe);
toc
%% compute accuracy
% [pt, pfa, pma, ma, fa, tota]=change_and_error(segmentation,double(refe));
% % figure;imshow(refe);
% disp('==========================='); 
% disp(['pf=',num2str(pfa)]);
% disp(['pm=',num2str(pma)]);
% disp(['pt=',num2str(pt)]);
% disp(['ma=',num2str(ma)]);
% disp(['fa=',num2str(fa)]);
% disp(['tota=',num2str(tota)]);
% toc %diplay compute time





