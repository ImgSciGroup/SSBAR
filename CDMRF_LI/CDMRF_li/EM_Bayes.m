function  [cm_em,T,miu,sigma]=EM_Bayes(Rou)
%利用EM方法估计参数；Bayes最小错误计算阈值T，得出变化结果cm_em
%Rou-输入的差分影像
%cm_em-初始变化检测结果
%T-估计的最优阈值
%miu-估计的两类均值
%sigma-估计的两类方差
[rr,cc]=size(Rou);
EM_Rou=reshape(Rou,rr*cc,1);
obj = gmdistribution.fit(EM_Rou,2);
if obj.mu(1,1)<obj.mu(2,1)%判定变化类别
    kn=1;kc=2;
else
    kn=2;kc=1;
end
miu_n=obj.mu(kn,1);
miu_c=obj.mu(kc,1);
miu=[miu_n,miu_c]';
sigma=zeros(1,1,2);
sigma_n=obj.Sigma(:,:,kn);% 这里是sigma的平方
sigma_c=obj.Sigma(:,:,kc);% 这里是sigma的平方
sigma(:,:,1)=sigma_n;
sigma(:,:,2)=sigma_c;
alpha_n=obj.PComponents(1,kn);
alpha_c=obj.PComponents(1,kc);
%求阈值
a=sigma_n-sigma_c;
b=2*(miu_n*sigma_c-miu_c*sigma_n);
c=miu_c^2*sigma_n-miu_n^2*sigma_c-2*sigma_c*sigma_n*log((alpha_c*sqrt(sigma_n))/(alpha_n*sqrt(sigma_c)));
if b^2-4*a*c>0
    T1=(-b+sqrt(b^2-4*a*c))/(2*a);
    T2=(-b-sqrt(b^2-4*a*c))/(2*a);
end
T=max(T1,T2);
% T=(miu_c^2-miu_n^2+2*sigma_c^2*(log(sigma_c)-log(alpha_c))+2*sigma_n^2*(log(alpha_n)-log(sigma_n)))/(2*(miu_c-miu_n));
cm_em=zeros(rr,cc);
cm_em(find(Rou>T))=1;
cm_em=cm_em+1;
%计算概率
% P=alpha_c.*exp(-(Rou-miu_c).^2/(2*sigma_c))/(sqrt(2*pi)*sqrt(sigma_c));
