clear;
close all;
 tic;
% [filenames,pathname,filter]=uigetfile({'*.jpg;*.tif;*.png;*.bmp'},'choose the multi-temperal images','MultiSelect','on');
% if filter==0
%     return;
% end
% 
% str1=[pathname, filenames{1}];
% im1 = imread(str1);
% 
% str2=[pathname, filenames{2}];
% im2 = imread(str2);
im1=imread('F:\Proposed-2021316\Chang Detection data\DaYuShan-HK\C-2\2007dopdyssub2C_CopyRaster.bmp');
im2=imread('F:\Proposed-2021316\Chang Detection data\DaYuShan-HK\C-2\2014dopdyssubC_CopyRaster.bmp');
ref=imread('F:\Proposed-2021316\Chang Detection data\DaYuShan-HK\C-2\C-21-08-09_GroundTruth2.bmp');
ref=ref==255;
% 
% [filename,pathname]=uigetfile({'*.jpg;*.tif;*.png'},'choose the reference image','MultiSelect','on');
% str=[pathname, filename];
% ref = imread(str);
%%
im1=double(im1);
im2=double(im2);

diff=sum((im1-im2).*(im1-im2),3);
diff_norm=(diff-min(min(diff)))./(max(max(diff))-min(min(diff))).*255;

%%
Img=diff_norm;
% Img=imread('I:\20170322\Research\ChangeDetection算法\算法代码\landslide_li\程序\Original data\road.png');
% Img = double(rgb2gray(Img));

%CD Method-Landslide-Li 
%[seg] =landslide_li( Img );
%imwrite(seg,'ELSE.tif');
%CD Method-CDMRF
[  seg ] =landslide_li_MRF( Img );
imwrite(seg,'CDMRF2.tif');
%CD Method-CVModel 
%  mask=mask_circle(Img,40);
%  mask = mask(:,:,1);
%  seg = cvmodel(Img,mask,60,0.2);

%CD Method-MLS
% seg=MLS_CD(Img,2);


%CD Method-EMMRF
 %seg=EM_MRF(.8,50,2,Img);


%toc;

%[poe1, pfa1, pma1, ma1, fa1, tota1]=change_and_error(seg,double(ref));
 %k=CohenKappa(double(seg),double(ref));
  %disp(['kappa=',num2str(k)]);
%[Completeness, Correctness, Quality]=change_and_error_landslide(seg,double(ref));

%CD Method-FCM
% seg3=FCM_CD(Img);


%%
%保存结果
 %dir=uigetdir; 
% imwrite(seg1==1,[dir,'\EM_MRF.tif']);
 %imwrite(seg==0,[dir,'\LSLUC.tif']);
 %imwrite(seg3==1,[dir,'\FCM.tif']);


