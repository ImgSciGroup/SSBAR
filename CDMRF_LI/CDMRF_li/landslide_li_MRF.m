function [ lab ] = landslide_li_MRF( I )
%UNTITLED2 Summary of this function goes here
%   Detailed explanation goes here

close all; clc;

T=1;
delt_T=1.5;
lamda=50;
M=5;
maxIter=40;
[h,w]=size(I);

% I_m=[I(:,2:w),zeros(h,1)];
% e=(I-I_m).^2;
% beta=(2*mean(e(:)))^(-1);
%  beta2 =(2*50^2)^(-1);

I=double(I);
% I=imstack2vectors(I);
miu=mean(I(:));
sigma=std(I(:));
% beta =(2*sigma^2)^(-1);

id_landslide=find((I>(miu+(T+delt_T)*sigma))|(I==(miu+(T+delt_T)*sigma)));
id_uncertain=find((I>(miu+T*sigma))&(I<miu+(T+delt_T)*sigma));
id_nonlandslide=find((I<miu+T*sigma)|I==(miu+T*sigma));


samp1=I(id_landslide);
samp2=I(id_nonlandslide);
un_region=I(id_uncertain);
%training
  
obj1 = gmdistribution.fit(samp1,5);
miu_c=obj1.mu;
miu_c=miu_c';
sigma_c=obj1.Sigma(1,:);
alpha_c=obj1.PComponents;
clear samp1;

obj2 = gmdistribution.fit(samp2,5);
miu_n=obj2.mu;
miu_n=miu_n';
sigma_n=obj2.Sigma(1,:);
alpha_n=obj2.PComponents;


%initial lable

% dens_c=zeros(size(un_region,1),M);
%I=imstack2vectors(I);
for i=1:M

dens_c(:,i)=alpha_c(i).*exp(-(un_region-miu_c(i)).^2/(2*sigma_c(i)))/(sqrt(2*pi)*sqrt(sigma_c(i)));
dens_n(:,i)=alpha_n(i).*exp(-(un_region-miu_n(i)).^2/(2*sigma_n(i)))/(sqrt(2*pi)*sqrt(sigma_n(i)));
% dens_c(:,i)=alpha_c(i).*exp(-(II-miu_c(i)).^2/(2*sigma_c(i)))/(sqrt(2*pi)*sqrt(sigma_c(i)));
% dens_n(:,i)=alpha_n(i).*exp(-(II-miu_n(i)).^2/(2*sigma_n(i)))/(sqrt(2*pi)*sqrt(sigma_n(i)));
end
P_I_O=sum(dens_c,2);
P_I_B=sum(dens_n,2);
%posterior probability of of the uncertain pixels
P_O_I=(P_I_O)./(P_I_O+P_I_B);
P_B_I=1-P_O_I;
% P_O_I=reshape(P_O_I,h,w);
% P_B_I=reshape(P_B_I,h,w);
P1=zeros(size(I));
P1(id_nonlandslide)=0;
P1(id_landslide)=1;
P1(id_uncertain)=P_O_I;

% figure,imshow(P1,[]);

P2=zeros(size(I));
P2(id_nonlandslide)=1;
P2(id_landslide)=0;
P2(id_uncertain)=P_B_I;
% figure,imshow(P2,[]);
un_region(P_O_I>.5)=1;
un_region(P_B_I>.5|P_B_I==.5)=0;
% 
% 
lab=zeros(size(I));

lab(id_nonlandslide)=0.2;
lab(id_landslide)=0.5;
%imwrite(lab,'lab.tif');
lab(id_uncertain)=un_region;
lab=reshape(lab,h,w);
% figure,imshow(lab,[])
% P1=P_O_I;
% P2=P_B_I;
% lab=P1>.5;

% se= strel('disk',2);
% fe=imerode(lab,se);
% lab=imreconstruct(fe,lab);

 figure,imshow(lab,[])
%four-connected neighbourhood
f=[0 1 0;1 0 1; 0 1 0];
%min-cut

iter=0;



% E1=cat(3,(0-log(P1+eps)), (0-log(P2+eps)));
% while(iter<maxIter)
%     [Ec En]= neigh(I,lab,beta);
% 
%     E2=cat(3,Ec,En);
% % a=-log(P1+eps);
% % b=lamda.*Ec;
%     E=E1+lamda.*E2;
% 
% %      ee1=E(:,:,1);
% %      ee2=E(:,:,2);
%     [tm,lab]=min(E,[],3);
%     
%     lab=lab-1;
%     lab=1-lab;
% %      figure,imshow(lab,[]);
%     iter=iter+1;
% end




end

function [Ec En]= neigh(I,label, beta)
nhood=[3 3];
[h,w] = size(I);


dat=repmat(0,size(I)+nhood-1);
lab=repmat(0,size(I)+nhood-1);;

dat(floor((nhood(1)-1)/2)+(1:h),floor((nhood(2)-1)/2)+(1:w)) = I;
lab(floor((nhood(1)-1)/2)+(1:h),floor((nhood(2)-1)/2)+(1:w)) = label;
% Find out what output type to make.
rows = 0:(nhood(1)-1);
cols = 0:(nhood(2)-1);

% Apply fun to each neighborhood of a
Ec=zeros(size(I));
En=zeros(size(I));
for i=1: h
    
    for j=1:w
        
        nx = dat(i+rows,j+cols);
        nxl=lab(i+rows,j+cols);
        
        x=nx(2,2);
        c2=nx(1,2);c1=nx(2,1);c3=nx(2,3);c4=nx(3,2);
        
        xl=nxl(2,2);
        c2l=nxl(1,2);c1l=nxl(2,1);c3l=nxl(2,3);c4l=nxl(3,2);

        xl_vec=[c1l,c2l,c3l,c4l];

        w_x1=exp(-beta*(x-c1)^2);
        w_x2=exp(-beta*(x-c2)^2);
        w_x3=exp(-beta*(x-c3)^2);
        w_x4=exp(-beta*(x-c4)^2);
        
        w_vec=[w_x1,w_x2,w_x3,w_x4];
        EcX=sum(w_vec(xl_vec==0));
        EnX=sum(w_vec(xl_vec==1));
        
        Ec(i,j)=EcX;
        En(i,j)=EnX;
    end
    

end
end


