% MIT License
% 
% Copyright (c) 2019 Yui Chun Leung
% 
% Permission is hereby granted, free of charge, to any person obtaining a copy
% of this software and associated documentation files (the "Software"), to deal
% in the Software without restriction, including without limitation the rights
% to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
% copies of the Software, and to permit persons to whom the Software is
% furnished to do so, subject to the following conditions:
% 
% The above copyright notice and this permission notice shall be included in all
% copies or substantial portions of the Software.
% 
% THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
% IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
% FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
% AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
% LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
% OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
% SOFTWARE.
%
% Modified for FI-GAN by Albert Argilaga, 2022

clear all; close all; clc;
%% Deep Convolutional Generative Adversarial Network
disp('Fractal Informed GAN - A.Argilaga, 2022')
disp('_______________________________________')

%% Load Data
load('551slicesXRCT.mat') %X-Ray CT scan unsaturated sand 
%data available: \url{https://doi.org/10.6084/m9.figshare.6938261.v1}
%new (crop scan)
px=184; %image size (square)
k=0;
grid=2; %px-->grid: %28-->13 56-->6 84xx>4 112-->3 184-->2 224-->1 
%LD100 248 LD50 264 304 -->LD70 320-->LD45 360 368-->LD40 400
sls=55;%1; %lenght of the CT scan image

%projs = {'1'; '2'; '3'; '4'; '5'; '6'; '7'; '8'; '9'; '10'};
if 1 %stacking the entire image by parts
    for i=1:grid 
        for j=1:grid
        prism(:,:,k*sls+1:(k+1)*sls) = ...
            unsatCTsoil(79+(i-1)*px:(78+px)+(i-1)*px, ...
            79+(j-1)*px:78+px+(j-1)*px,1:sls); %2D plane
        %trainX = unsatCTsoil; %106 78 65
        %imwrite(prism(:,:), 'img' projs{k+1} '.png');
        k=k+1;
        end
    end
pas=1; %number of pases for the additional random sample per slice
    for i=k+1:k+pas 
        for j=1:sls
            ranx=randi(368+1-px);
            rany=randi(368+1-px);
            prism(:,:,j+(i-1)*sls) = ...
            unsatCTsoil(78+ranx:77+px+ranx, ...
                        78+rany:77+px+rany,j); %2D plane
        end
    end
end

prism = prism(:,:,randperm(size(prism,3)));

%data augmentation x8 (4 rotations and 4 flips)
% for i=125:275 %R90
% prism(:,:,i)=rot90(prism(:,:,i));
% end
% for i=225:400 %H Flip
% prism(:,:,i)=flip(prism(:,:,i));
% end
% for i=350:size(prism,3) %R180
% prism(:,:,i)=rot90(prism(:,:,i));
% prism(:,:,i)=rot90(prism(:,:,i));
% end

size(prism);
dispstr=['Database size :',num2str(ans)];
disp(dispstr)
trainX=preprocess(prism,px);
% compute database physical property (Kolmogorov dimension)
disp('Calculating fractal dimension...')
tic
for i=1:size(trainX,4) %this can be parallelized with parfor if needed
    mdf(i,:) = boxc(trainX(:,:,:,i),px,1);  
end
mean(mdf);
dispstr=['Pore, water, gas mean values: ',num2str(ans)];
disp(dispstr)
toc

warning('off')
%% Settings
settings.latentDim = 100;
settings.batch_size = 5; settings.image_size = [px,px,1]; %[56,56,1]; 
settings.lrD = 0.00010; settings.lrG = 0.00025; settings.beta1 = 0.50;
settings.beta2 = 0.999; settings.maxepochs = 150

%% Initialization
%% Generator
fc=1/1; % change network complexity, need change also in the 
% Generator and discriminator functions
paramsGen.FCW1 = dlarray(initializeGaussian([fc*128*round(px^2/16),...
    settings.latentDim]));
paramsGen.FCb1 = dlarray(zeros(fc*128*round(px^2/16),1,'single'));
paramsGen.TCW1 = dlarray(initializeGaussian([3,3,fc*128,fc*128]));
paramsGen.TCb1 = dlarray(zeros(fc*128,1,'single'));
paramsGen.BNo1 = dlarray(zeros(fc*128,1,'single'));
paramsGen.BNs1 = dlarray(ones(fc*128,1,'single'));
paramsGen.TCW2 = dlarray(initializeGaussian([3,3,fc*64,fc*128]));
paramsGen.TCb2 = dlarray(zeros(fc*64,1,'single'));
paramsGen.BNo2 = dlarray(zeros(fc*64,1,'single'));
paramsGen.BNs2 = dlarray(ones(fc*64,1,'single'));
paramsGen.CNW1 = dlarray(initializeGaussian([3,3,fc*64,1]));
paramsGen.CNb1 = dlarray(zeros(1,1,'single'));
stGen.BN1 = []; stGen.BN2 = [];

%% Discriminator
paramsDis.CNW1 = dlarray(initializeGaussian([3,3,1,fc*32]));
paramsDis.CNb1 = dlarray(zeros(fc*32,1,'single'));
paramsDis.CNW2 = dlarray(initializeGaussian([3,3,fc*32,fc*64]));
paramsDis.CNb2 = dlarray(zeros(fc*64,1,'single'));
paramsDis.BNo1 = dlarray(zeros(fc*64,1,'single'));
paramsDis.BNs1 = dlarray(ones(fc*64,1,'single'));
paramsDis.CNW3 = dlarray(initializeGaussian([3,3,fc*64,fc*128]));
paramsDis.CNb3 = dlarray(zeros(fc*128,1,'single'));
paramsDis.BNo2 = dlarray(zeros(fc*128,1,'single'));
paramsDis.BNs2 = dlarray(ones(fc*128,1,'single'));
paramsDis.CNW4 = dlarray(initializeGaussian([3,3,fc*128,fc*256]));
paramsDis.CNb4 = dlarray(zeros(fc*256,1,'single'));
paramsDis.BNo3 = dlarray(zeros(fc*256,1,'single'));
paramsDis.BNs3 = dlarray(ones(fc*256,1,'single'));
paramsDis.FCW1 = dlarray(initializeGaussian([1,fc*256*px^2/64]));
paramsDis.FCb1 = dlarray(zeros(1,1,'single'));
stDis.BN1 = []; stDis.BN2 = []; stDis.BN3 = [];

% average Gradient and average Gradient squared holders
avgG.Dis = []; avgGS.Dis = []; avgG.Gen = []; avgGS.Gen = [];
%% Train
numIterations = floor(size(trainX,4)/settings.batch_size);
disp("Number of iterations per epoch: "+numIterations)
disp("Calculating total time...")

out = false; epoch = 0; global_iter = 0;
%fh=waitbar(0,'Epoch progress')
hf = waitbar(0,'0','Name','Epoch progress... ');
while ~out
    tic; 
    trainXshuffle = trainX(:,:,:,randperm(size(trainX,4)));
    %fprintf('Epoch %d\n',epoch) 
    for i=1:numIterations
        waitbar(i/numIterations,hf,sprintf('%5.2f%c',i/numIterations*100,'%'))
        global_iter = global_iter+1;
        noise = gpdl(randn([settings.latentDim,settings.batch_size]),'CB');
        %noise = gpdl(-1 + (1+1)*rand([settings.latentDim,.
        idx = (i-1)*settings.batch_size+1:i*settings.batch_size;
        XBatch=gpdl(single(trainXshuffle(:,:,:,idx)),'SSCB');

        [GradGen,GradDis,stGen,stDis] = ...
                dlfeval(@modelGradients,XBatch,noise,...
                paramsGen,paramsDis,stGen,stDis,px,mdf,epoch);

        % Update Discriminator network parameters
        [paramsDis,avgG.Dis,avgGS.Dis] = ...
            adamupdate(paramsDis, GradDis, ...
            avgG.Dis, avgGS.Dis, global_iter, ...
            settings.lrD, settings.beta1, settings.beta2);

        % Update Generator network parameters
        [paramsGen,avgG.Gen,avgGS.Gen] = ...
            adamupdate(paramsGen, GradGen, ...
            avgG.Gen, avgGS.Gen, global_iter, ...
            settings.lrG, settings.beta1, settings.beta2);
        
        if i==1 || rem(i,20)==0
            progressplot(paramsGen,stGen,settings,px,grid,epoch,i);
%% outputs an animated gif with the training
%             if i==1 || (epoch>=0 && i==1) 
%                 h = gcf;
%                 % Capture the plot as an image 
%                 frame = getframe(h); 
%                 im = frame2im(frame); 
%                 [imind,cm] = rgb2ind(im,256); 
%                 % Write to the GIF File 
%                 if epoch == 0
%                   imwrite(imind,cm,'DCGANmnist.gif','gif', 'Loopcount',inf); 
%                 else 
%                   imwrite(imind,cm,'DCGANmnist.gif','gif','WriteMode','append'); 
%                 end 
%             end
        end
        
    end
    elapsedTime = toc;
    if epoch==0
    ett=settings.maxepochs*toc/3600;
    ettm=ett-24;
    disp("Estimated total time: "+ett+" h or one day"+ettm+" h")
    disp("Training...")
    end
    disp("Epoch "+epoch+". Time taken for epoch = "+elapsedTime + "s")
    epoch = epoch+1;
    if epoch == settings.maxepochs
        out = true;
    end    
end
%% Helper Functions
%% preprocess
function x = preprocess(x,px)
x = double(x)/255;
x = (x-.5)/.5;
x = reshape(x,px,px,1,[]);
end
%% extract data
function x = gatext(x)
x = gather(extractdata(x));
end
%% gpu dl array wrapper
function dlx = gpdl(x,labels)
dlx = gpuArray(dlarray(x,labels));
end
%% Weight initialization
function parameter = initializeGaussian(parameterSize,sigma)
if nargin < 2
    sigma = 0.05;
end
parameter = randn(parameterSize, 'single') .* sigma;
end
%% Generator
function [dly,st] = Generator(dlx,params,st,px)
fc=1/1;
% fully connected
dly = fullyconnect(dlx,params.FCW1,params.FCb1);
dly = leakyrelu(dly,0.2);
% transposed convolution
dly = gpdl(reshape(dly,round(px/4),round(px/4),fc*128,[]),'SSCB');
dly = dltranspconv(dly,params.TCW1,params.TCb1,...
    'Stride',2,'Cropping','same');
if isempty(st.BN1)
    [dly,st.BN1.mu,st.BN1.sig] = batchnorm(dly,...
        params.BNo1,params.BNs1,'MeanDecay',0.8);
else
    [dly,st.BN1.mu,st.BN1.sig] = batchnorm(dly,params.BNo1,...
        params.BNs1,st.BN1.mu,st.BN1.sig,...
        'MeanDecay',.8);
end
dly = leakyrelu(dly,0.2);
dly = dltranspconv(dly,params.TCW2,params.TCb2,...
    'Stride',2,'Cropping','same');
if isempty(st.BN2)
    [dly,st.BN2.mu,st.BN2.sig] = batchnorm(dly,...
        params.BNo2,params.BNs2,'MeanDecay',0.8);
else
    [dly,st.BN2.mu,st.BN2.sig] = batchnorm(dly,params.BNo2,...
        params.BNs2,st.BN2.mu,st.BN2.sig,...
        'MeanDecay',.8);
end
dly = leakyrelu(dly,0.2);
dly = dlconv(dly,params.CNW1,params.CNb1,...
            'Padding','same');
% tanh
dly = tanh(dly);
end
%% Discriminator
function [dly,st] = Discriminator(dlx,params,st,px)
% convolution
fc=1/1;
dly = dlconv(dlx,params.CNW1,params.CNb1,...
            'Stride',2,'Padding','same');
dly = leakyrelu(dly,0.2);
dly = dropout(dly);
%2
dly = dlconv(dly,params.CNW2,params.CNb2,...
            'Stride',2,'Padding','same');
if isempty(st.BN1)
    [dly,st.BN1.mu,st.BN1.sig] = batchnorm(dly,...
        params.BNo1,params.BNs1,'MeanDecay',0.8);
else
    [dly,st.BN1.mu,st.BN1.sig] = batchnorm(dly,params.BNo1,...
        params.BNs1,st.BN1.mu,st.BN1.sig,...
        'MeanDecay',0.8);
end
dly = leakyrelu(dly,0.2);
dly = dropout(dly);
%3
dly = dlconv(dly,params.CNW3,params.CNb3,...
            'Stride',2,'Padding','same');
if isempty(st.BN2)
    [dly,st.BN2.mu,st.BN2.sig] = batchnorm(dly,...
        params.BNo2,params.BNs2,'MeanDecay',0.8);
else
    [dly,st.BN2.mu,st.BN2.sig] = batchnorm(dly,params.BNo2,...
        params.BNs2,st.BN2.mu,st.BN2.sig,...
        'MeanDecay',0.8);
end
dly = leakyrelu(dly,0.2);
dly = dropout(dly);
%4
dly = dlconv(dly,params.CNW4,params.CNb4,...
            'Stride',1,'Padding','same');
if isempty(st.BN3)
    [dly,st.BN3.mu,st.BN3.sig] = batchnorm(dly,...
        params.BNo3,params.BNs3,'MeanDecay',0.8);
else
    [dly,st.BN3.mu,st.BN3.sig] = batchnorm(dly,params.BNo3,...
        params.BNs3,st.BN3.mu,st.BN3.sig,...
        'MeanDecay',0.8);
end
dly = leakyrelu(dly,0.2);
dly = dropout(dly);

% Fully connected
dly = gpdl(reshape(dly,px^2/64*fc*256,[]),'CB');
dly = fullyconnect(dly,params.FCW1,params.FCb1);
% sigmoid
dly = sigmoid(dly);
end
%% modelGradients
function [GradGen,GradDis,stGen,stDis]=modelGradients(x,z,paramsGen,...
    paramsDis,stGen,stDis,px,mdf_real,nit)
[fake_images,stGen] = Generator(z,paramsGen,stGen,px);


%FD = parfeval(@Discriminator,2,fake_images,paramsDis,stDis,px);
%[d_output_fake,stDis] = fetchOutputs(FD)


if nit < 3 %start semi-supervison after epoch 75
d_output_real = Discriminator(x,paramsDis,stDis,px);
[d_output_fake,stDis] = Discriminator(fake_images,paramsDis,stDis,px);
% Loss due to true or not
d_loss = -mean(.9*log(d_output_real+eps)+log(1-d_output_fake+eps));
g_loss = mean(-log(d_output_fake+eps));
else
%two-sided Wilcoxon rank sum test for the fake image discrimination
%mdf_fake = boxc(fake_images,px,size(fake_images,4));
FD = parfeval(boxc,1,fake_images,px,size(fake_images,4));
d_output_real = Discriminator(x,paramsDis,stDis,px);
[d_output_fake,stDis] = Discriminator(fake_images,paramsDis,stDis,px);
mdf_fake = fetchOutputs(FD)

%mdf_fake = parfeval(boxc,fake_images,px,size(fake_images,4))

%%choose one of the three: pore, water or gas information
%d_pfake=ranksum(mdf_real(:,1),mdf_fake(:,1)); %pore
d_pfake=ranksum(mdf_real(:,2),mdf_fake(:,2)); %water
%d_pfake=ranksum(mdf_real(:,3),mdf_fake(:,3)); %gas

% Loss due to true or not
d_loss = -mean(.9*log(d_output_real+eps)+log(1-d_output_fake+eps));
% choose loss function for the informed discriminator
%g_loss = -mean(log(d_output_fake+eps)+log(d_pfake+eps))/2; %K4
g_loss = -mean(log(d_output_fake+eps)+log(d_pfake+eps)); %K5
%g_loss = mean(((log(d_output_fake+eps)).^2+ ...
                %(log(d_pfake+eps)).^2).^(1/2)); %K6
%g_loss = mean((-log((d_output_fake+eps).^2)- ...
                %log((d_pfake+eps).^2)).^(1/2));%K7
end

% Loss due to true or not Wassertian
%d_loss = .5*mean(-d_output_real+d_output_fake);
%g_loss = mean(-d_output_fake);

% For each network, calculate the gradients with respect to the loss.
GradGen = dlgradient(g_loss,paramsGen,'RetainData',true);
GradDis = dlgradient(d_loss,paramsDis);
end
%% progressplot
function progressplot(paramsGen,stGen,settings,px,gr,epoch,i)
r = gr; c = gr;
noise = gpdl(randn([settings.latentDim,1*1]),'CB');
gen_imgs = Generator(noise,paramsGen,stGen,px);
gen_imgs = reshape(gen_imgs,px,px,[]);

fig = gcf;
if ~isempty(fig.Children)
    delete(fig.Children)
end

I = imtile(gatext(gen_imgs));
I = rescale(I);
imagesc(I)
axis square
title("Kolmogorov dimension informed GAN - X-Ray CT")
colormap gray

drawnow;

%save as png image
%str = "img/px" + px + "epoch" + epoch + "i" + i  + ".png";
%imwrite(I, str);

end
%% dropout
function dly = dropout(dlx)
if nargin < 2
    p = .3;
end
[n,d] = rat(p);
mask = randi([1,d],size(dlx));
mask(mask<=n)=0;
mask(mask>n)=1;
dly = dlx.*mask;
end

function mdf = boxc(x,px,bs)    
%Physical assitance (Kolmogorov dimension) of real image
imrv=reshape(x(:,:,1,:),px,px,bs,[]);
mdf=zeros(bs,3);
for i=1:bs %Batch size loop
    imr=(imrv(:,:,i)+1)/2;
    birp = (imr<0.7); %pore histogram thresholds, usually 0.15 and 0.75
    birw = (imr>0.15 & imr<0.7); %water histogram thresholds, usually 0.15 and 0.75
    birg = (imr<0.15); %gas histogram thresholds, usually 0.15 and 0.75

    %%
    [np,rp] = boxcountGAN(birp); %'slope'
    [nw,rw] = boxcountGAN(birw);
    [ng,rg] = boxcountGAN(birg);
    %%
    % The boxcount shows that the local exponent is approximately constant for
    % less than one decade, in the range 8 < R < 128 (the 'exact' value of Df
    % depends on the threshold, 80 gray levels here):
    dfp = -diff(log(np))./diff(log(rp));
    dfw = -diff(log(nw))./diff(log(rw));
    dfg = -diff(log(ng))./diff(log(rg));
    %disp(['Fractal dimension, Df = ' num2str(mean(df(1:8))) ' +/- ' num2str(std(df(4:8)))]);
    mdf(i,1)=mean(dfp(1:5));
    mdf(i,2)=mean(dfw(1:5));
    mdf(i,3)=mean(dfg(1:5));
end
end

function [n,r] = boxcountGAN(c,varargin)
%BOXCOUNT  Box-Counting of a D-dimensional array (with D=1,2,3).
%   [N, R] = BOXCOUNT(C), where C is a D-dimensional array (with D=1,2,3),
%   counts the number N of D-dimensional boxes of size R needed to cover
%   the nonzero elements of C. The box sizes are powers of two, i.e., 
%   R = 1, 2, 4 ... 2^P, where P is the smallest integer such that
%   MAX(SIZE(C)) <= 2^P. If the sizes of C over each dimension are smaller
%   than 2^P, C is padded with zeros to size 2^P over each dimension (e.g.,
%   a 320-by-200 image is padded to 512-by-512). The output vectors N and R
%   are of size P+1. For a RGB color image (m-by-n-by-3 array), a summation
%   over the 3 RGB planes is done first.
%
%   The Box-counting method is useful to determine fractal properties of a
%   1D segment, a 2D image or a 3D array. If C is a fractal set, with
%   fractal dimension DF < D, then N scales as R^(-DF). DF is known as the
%   Minkowski-Bouligand dimension, or Kolmogorov capacity, or Kolmogorov
%   dimension, or simply box-counting dimension.
%
%   BOXCOUNT(C,'plot') also shows the log-log plot of N as a function of R
%   (if no output argument, this option is selected by default).
%
%   BOXCOUNT(C,'slope') also shows the semi-log plot of the local slope
%   DF = - dlnN/dlnR as a function of R. If DF is contant in a certain
%   range of R, then DF is the fractal dimension of the set C. The
%   derivative is computed as a 2nd order finite difference (see GRADIENT).
%
%   The execution time depends on the sizes of C. It is fastest for powers
%   of two over each dimension.
%
%   Example:
%
%      % Plots the box-count and the fractal dimension of a 2D fractal set
%      % of size 512^2 (obtained by RANDCANTOR), with fractal dimension
%      % DF = 2 + log(P) / log(2) = 1.68 (with P=0.8).
%      c = randcantor(0.8, 512, 2);
%      boxcount(c);
%      figure, boxcount(c, 'slope');
%
%   F. Moisy
%   Revision: 2.10,  Date: 2008/07/09

% History:
% 2006/11/22: v2.00, joined into a single file boxcountn (n=1,2,3).
% 2008/07/09: v2.10, minor improvements
%
% Modified by Albert Argilaga for FI-GAN
% Revision: 3.00,  Date: 2022/09/21

% control input argument
error(nargchk(1,2,nargin));

% check for true color image (m-by-n-by-3 array)
if ndims(c)==3
    if size(c,3)==3 && size(c,1)>=8 && size(c,2)>=8
        c = sum(c,3);
    end
end

c = logical(squeeze(c));

dim = ndims(c); % dim is 2 for a vector or a matrix, 3 for a cube
if not(dim == 2)
    error('Only for 2D');
end

width = max(size(c));    % largest size of the box
p = log(width)/log(2);   % nbre of generations

% remap the array if the sizes are not all equal,
% or if they are not power of two
% (this slows down the computation!)
if p~=round(p) || any(size(c)~=width)
    p = ceil(p);
    width = 2^p;
    mz = zeros(width, width);
    mz(1:size(c,1), 1:size(c,2)) = c;
    c = mz;
end

n=zeros(1,p+1); % pre-allocate the number of box of size r

%------------------- 2D boxcount only ---------------------%
        n(p+1) = sum(c(:));
        for g=(p-1):-1:0
            siz = 2^(p-g);
            siz2 = round(siz/2);
            for i=1:siz:(width-siz+1)
                for j=1:siz:(width-siz+1)
                    c(i,j) = ( c(i,j) || c(i+siz2,j) || c(i,j+siz2) || c(i+siz2,j+siz2) );
                end
            end
            n(g+1) = sum(sum(c(1:siz:(width-siz+1),1:siz:(width-siz+1))));
        end

n = n(end:-1:1);
r = 2.^(0:p); % box size (1, 2, 4, 8...)

% if any(strncmpi(varargin,'slope',1))
%     s=-gradient(log(n))./gradient(log(r));
%     semilogx(r, s, 's-');
%     ylim([0 dim]);
%     xlabel('r, box size'); ylabel('- d ln n / d ln r, local dimension');
%     title([num2str(dim) 'D box-count']);
% elseif nargout==0 || any(strncmpi(varargin,'plot',1))
%     loglog(r,n,'s-');
%     xlabel('r, box size'); ylabel('n(r), number of boxes');
%     title([num2str(dim) 'D box-count']);
% end
if nargout==0
    clear r n
end
end